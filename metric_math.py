"""Shared validation and metrics for realized portfolio returns."""

import math
from numbers import Real
from typing import Any, Dict, Mapping, Optional, TypedDict

import numpy as np
import pandas as pd


class AnnualizationSettings(TypedDict):
    """Effective analysis assumptions stored in portfolio/run metadata."""

    periods_per_year: float
    interval: Optional[str]
    annualization_legacy_default: bool


def validate_periods_per_year(value: float) -> float:
    """Return a finite positive real factor, rejecting bools and coercion."""
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError("periods_per_year must be a finite positive number")
    return float(value)


def resolve_annualization(
    periods_per_year: Optional[float],
    *,
    interval: Optional[str] = None,
    recorded: Optional[Mapping[str, Any]] = None,
) -> AnnualizationSettings:
    """Resolve explicit, recorded, then legacy daily analysis assumptions.

    Only absent intervals or stripped, case-insensitive '1d'/'daily' labels
    permit the legacy 252 default. Labels never select a market calendar.
    An explicit factor must match a recorded factor. Inputs are not modified.
    """
    recorded = {} if recorded is None else recorded
    interval = recorded.get("interval", interval)
    inherited = None
    if "periods_per_year" in recorded:
        inherited = validate_periods_per_year(recorded["periods_per_year"])
    legacy = False
    if periods_per_year is not None:
        factor = validate_periods_per_year(periods_per_year)
        if inherited is not None and factor != inherited:
            raise ValueError(
                "Explicit periods_per_year conflicts with portfolio"
            )
    elif inherited is not None:
        factor = inherited
        legacy = recorded.get("annualization_legacy_default", False)
    else:
        if interval is not None and (
            not isinstance(interval, str)
            or interval.strip().lower() not in ("1d", "daily")
        ):
            raise ValueError(
                f"Explicit periods_per_year required for interval {interval!r}"
            )
        factor = 252.0
        legacy = True
    return {
        "periods_per_year": factor,
        "interval": interval,
        "annualization_legacy_default": legacy,
    }


def validate_portfolio(portfolio: pd.DataFrame, initial_capital: float) -> None:
    """Reject invalid accounting data or equity inconsistent with returns.

    Equity must match compounded returns within relative tolerance 1e-9
    and absolute tolerance 1e-8. A first-row loss is permitted, as is exact
    bankruptcy. Returns below -100% and negative equity are unsupported.
    """
    if not math.isfinite(initial_capital) or initial_capital <= 0:
        raise ValueError("initial_capital must be finite and positive")
    if portfolio.empty:
        raise ValueError("Empty portfolio data")
    required = ("strategy_returns", "portfolio_value", "position")
    for column in required:
        if column not in portfolio:
            raise ValueError(f"Portfolio must contain {column}")
        if not pd.api.types.is_numeric_dtype(
            portfolio[column]
        ) or pd.api.types.is_complex_dtype(portfolio[column]):
            raise ValueError(f"{column} must contain real numeric values")
        try:
            values = portfolio[column].to_numpy(dtype=float)
        except (TypeError, ValueError) as error:
            raise ValueError(f"{column} must contain finite numbers") from error
        if values.ndim != 1 or not np.isfinite(values).all():
            raise ValueError(f"{column} must contain finite numbers")
    returns = portfolio["strategy_returns"].to_numpy(dtype=float)
    equity = portfolio["portfolio_value"].to_numpy(dtype=float)
    if (returns < -1).any():
        raise ValueError("strategy_returns must not be below -1")
    if (equity < 0).any():
        raise ValueError("portfolio_value must be nonnegative")
    with np.errstate(over="ignore", invalid="ignore"):
        expected_equity = initial_capital * np.cumprod(1 + returns)
    if not np.isfinite(expected_equity).all():
        raise ValueError("Compounded portfolio values must remain finite")
    if not np.allclose(equity, expected_equity, rtol=1e-9, atol=1e-8):
        raise ValueError(
            "portfolio_value is inconsistent with strategy_returns"
        )


def calculate_required_metrics(
    portfolio: pd.DataFrame,
    initial_capital: float,
    risk_free_rate: float,
    *,
    periods_per_year: float = 252,
) -> Dict[str, float]:
    """Calculate finite metrics on validated returns and actual equity.

    Annualization uses explicit observations per year (default 252) and
    arithmetic mean returns; risk_free_rate remains an annual rate.
    Sample volatility is zero with fewer than two observations. Drawdown
    includes initial capital in the running peak, including on the first row.
    """
    periods_per_year = validate_periods_per_year(periods_per_year)
    validate_portfolio(portfolio, initial_capital)
    if not math.isfinite(risk_free_rate):
        raise ValueError("risk_free_rate must be finite")
    returns = portfolio["strategy_returns"].astype(float)
    equity = portfolio["portfolio_value"].to_numpy(dtype=float)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        annual_return = float(returns.mean() * periods_per_year)
        volatility = (
            float(returns.std() * np.sqrt(periods_per_year))
            if len(returns) > 1
            else 0.0
        )
        peak = np.maximum.accumulate(np.maximum(equity, initial_capital))
        metrics = {
            "total_return": float(equity[-1] / initial_capital - 1),
            "annual_return": annual_return,
            "sharpe_ratio": (
                (annual_return - risk_free_rate) / volatility
                if volatility != 0
                else 0.0
            ),
            "max_drawdown": float(((equity - peak) / peak).min()),
            "volatility": volatility,
        }
    if not all(math.isfinite(value) for value in metrics.values()):
        raise ValueError("Performance metrics must remain finite")
    return metrics
