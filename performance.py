"""Analyze allocated portfolio returns and reconstruct stake scenarios."""

import math
from copy import deepcopy
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from base_strategy import TradingConfig
from exposure import allocate_portfolio
from metric_math import (
    calculate_required_metrics,
    resolve_annualization,
    validate_portfolio,
)


class PerformanceAnalyzer:
    """Analyze actual equity and returns without applying allocation twice.

    periods_per_year overrides absent portfolio assumptions and must agree
    with any recorded factor. When omitted, each call inherits portfolio
    attrs['analysis_settings'], then defaults to 252 for daily/absent context.
    """

    def __init__(
        self,
        initial_cash: float,
        stake: float,
        commission: float,
        optional_metrics: Optional[List[str]] = None,
        *,
        risk_free_rate: float = 0.02,
        exposure_mode: str = "proportional",
        periods_per_year: Optional[float] = None,
    ):
        self.config = TradingConfig(
            initial_capital=initial_cash,
            transaction_cost_bps=commission * 10000,
            risk_free_rate=risk_free_rate,
            stake=stake,
            exposure_mode=exposure_mode,
            periods_per_year=periods_per_year,
        )
        self.config.validate()
        self.stake = stake
        self.optional_metrics = list(optional_metrics or [])
        self.optional_metric_functions = {
            "sortino_ratio": self._calculate_sortino_ratio,
            "win_ratio": self._calculate_win_ratio,
            "avg_trade_return": self._calculate_avg_trade_return,
            "calmar_ratio": self._calculate_calmar_ratio,
        }
        for metric in self.optional_metrics:
            if metric not in self.optional_metric_functions:
                raise ValueError(f"Unsupported optional metric: {metric}")

    def _calculate_sortino_ratio(
        self, portfolio: pd.DataFrame, returns: pd.Series
    ) -> float:
        """Use negative-return sample deviation, or zero if not estimable."""
        downside_returns = returns[returns < 0]
        factor = resolve_annualization(
            self.config.periods_per_year,
            recorded=portfolio.attrs.get("analysis_settings"),
        )["periods_per_year"]
        downside_volatility = (
            float(downside_returns.std() * np.sqrt(factor))
            if len(downside_returns) > 1
            else 0.0
        )
        annual_return = float(returns.mean() * factor)
        return (
            (annual_return - self.config.risk_free_rate) / downside_volatility
            if downside_volatility != 0
            else 0.0
        )

    def _calculate_win_ratio(
        self, portfolio: pd.DataFrame, returns: pd.Series
    ) -> float:
        """Return the fraction of observations with a positive return."""
        return float((returns > 0).sum() / len(returns))

    def _calculate_avg_trade_return(
        self, portfolio: pd.DataFrame, returns: pd.Series
    ) -> float:
        """Average returns on position-change rows, not completed trades."""
        source_mode = self._source_exposure_mode(portfolio)
        if "unit_position" in portfolio:
            positions = portfolio["unit_position"].to_numpy(dtype=float)
        elif source_mode == "fixed_cash":
            prior_equity = portfolio["portfolio_value"].shift(1)
            prior_equity.iloc[0] = self.config.initial_capital
            positions = (
                portfolio["position"].astype(float) * prior_equity
            ).to_numpy(dtype=float)
        else:
            positions = portfolio["position"].to_numpy(dtype=float)
        if positions.ndim != 1 or not np.isfinite(positions).all():
            raise ValueError("Position metadata must contain finite numbers")
        changes = np.zeros(len(positions), dtype=bool)
        changes[1:] = ~np.isclose(
            positions[1:], positions[:-1], rtol=1e-9, atol=1e-12
        )
        trade_returns = returns[changes]
        return float(trade_returns.mean()) if not trade_returns.empty else 0.0

    def _calculate_calmar_ratio(
        self, portfolio: pd.DataFrame, returns: pd.Series
    ) -> float:
        """Divide arithmetic annual return by initial-capital-aware drawdown."""
        metrics = calculate_required_metrics(
            portfolio,
            self.config.initial_capital,
            self.config.risk_free_rate,
            periods_per_year=resolve_annualization(
                self.config.periods_per_year,
                recorded=portfolio.attrs.get("analysis_settings"),
            )["periods_per_year"],
        )
        drawdown = abs(metrics["max_drawdown"])
        return metrics["annual_return"] / drawdown if drawdown != 0 else 0.0

    def analyze(self, portfolio: pd.DataFrame) -> Dict[str, float]:
        """Calculate finite metrics from already allocated returns and equity.

        Raises:
            ValueError: Portfolio data is invalid, internally inconsistent,
                or would produce nonfinite metrics.
        """
        self.config.validate()
        if (
            portfolio.attrs.get("execution_mode") == "on_bar"
            and "avg_trade_return" in self.optional_metrics
        ):
            raise ValueError(
                "avg_trade_return is undefined for event portfolios"
            )
        settings = resolve_annualization(
            self.config.periods_per_year,
            recorded=portfolio.attrs.get("analysis_settings"),
        )
        metrics = calculate_required_metrics(
            portfolio,
            self.config.initial_capital,
            self.config.risk_free_rate,
            periods_per_year=settings["periods_per_year"],
        )
        returns = portfolio["strategy_returns"].astype(float)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            for metric in self.optional_metrics:
                metrics[metric] = self.optional_metric_functions[metric](
                    portfolio, returns
                )
        if not all(math.isfinite(value) for value in metrics.values()):
            raise ValueError("Performance metrics must remain finite")
        return metrics

    def _source_exposure_mode(self, portfolio: pd.DataFrame) -> str:
        """Validate uniform source metadata or use the configured mode."""
        if "exposure_mode" not in portfolio:
            return self.config.exposure_mode
        modes = portfolio["exposure_mode"]
        if (
            not isinstance(modes, pd.Series)
            or modes.isna().any()
            or not modes.isin(["proportional", "fixed_cash"]).all()
            or modes.nunique() != 1
        ):
            raise ValueError(
                "exposure_mode metadata must be uniform and supported"
            )
        return str(modes.iloc[0])

    def compare_stakes(
        self,
        portfolio: pd.DataFrame,
        stakes: List[float],
        *,
        source_stake: Optional[float] = None,
        exposure_mode: Optional[str] = None,
    ) -> pd.DataFrame:
        """Rebuild independent scenarios without mutating inputs or state.

        Engine portfolios supply unit_strategy_returns and unit_position.
        For external portfolios without both columns, returns and positions
        are assumed to represent full-capital exposure unless source_stake
        explicitly declares their allocation. The analyzer's stake never
        determines that baseline. Target stakes may range from zero to capital;
        an explicit source_stake must be positive and no larger than capital.
        Source exposure_mode metadata takes precedence over analyzer config.
        The target defaults to that source mode; exposure_mode overrides only
        the target allocation, never how source returns are reconstructed.
        """
        if portfolio.attrs.get("execution_mode") == "on_bar":
            raise ValueError(
                "compare_stakes requires strategy reruns for event portfolios"
            )
        self.config.validate()
        capital = self.config.initial_capital
        validate_portfolio(portfolio, capital)
        settings = resolve_annualization(
            self.config.periods_per_year,
            recorded=portfolio.attrs.get("analysis_settings"),
        )
        source_mode = self._source_exposure_mode(portfolio)
        target_mode = source_mode if exposure_mode is None else exposure_mode
        if target_mode not in ("proportional", "fixed_cash"):
            raise ValueError("Unsupported exposure_mode")
        if source_stake is not None and (
            not math.isfinite(source_stake) or not 0 < source_stake <= capital
        ):
            raise ValueError("source_stake must be finite and in (0, capital]")
        for stake in stakes:
            if not math.isfinite(stake) or not 0 <= stake <= capital:
                raise ValueError(
                    "Target stake must be finite and in [0, capital]"
                )

        unit_columns = ("unit_strategy_returns", "unit_position")
        available = [column in portfolio for column in unit_columns]
        if any(available) and not all(available):
            raise ValueError(
                "Both unit_strategy_returns and unit_position are required"
            )
        if all(available):
            try:
                unit_returns = portfolio[unit_columns[0]].to_numpy(dtype=float)
                unit_position = portfolio[unit_columns[1]].to_numpy(dtype=float)
            except (TypeError, ValueError) as error:
                raise ValueError(
                    "Unit metadata must contain finite numbers"
                ) from error
        else:
            source_amount = capital if source_stake is None else source_stake
            if source_mode == "fixed_cash":
                prior_equity = portfolio["portfolio_value"].shift(1)
                prior_equity.iloc[0] = capital
                scale = prior_equity.to_numpy(dtype=float) / source_amount
            else:
                scale = capital / source_amount
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                unit_returns = (
                    portfolio["strategy_returns"].to_numpy(dtype=float) * scale
                )
                unit_position = (
                    portfolio["position"].to_numpy(dtype=float) * scale
                )
        if (
            unit_returns.ndim != 1
            or unit_position.ndim != 1
            or not np.isfinite(unit_returns).all()
            or not np.isfinite(unit_position).all()
        ):
            raise ValueError("Unit metadata must contain finite numbers")

        results = []
        for stake in stakes:
            scenario = allocate_portfolio(
                pd.Series(unit_returns, index=portfolio.index),
                pd.Series(unit_position, index=portfolio.index),
                capital,
                stake,
                target_mode,
            )
            scenario.attrs = deepcopy(portfolio.attrs)
            scenario.attrs["analysis_settings"] = dict(settings)
            metrics = self.analyze(scenario)
            metrics["stake"] = stake
            results.append(metrics)
        return pd.DataFrame(results)
