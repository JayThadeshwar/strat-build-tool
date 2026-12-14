"""Shared validation and metrics for realized portfolio returns."""

import math
from typing import Dict

import numpy as np
import pandas as pd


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
) -> Dict[str, float]:
    """Calculate finite metrics on validated returns and actual equity.

    Annualization uses 252 observations and arithmetic mean returns.
    Sample volatility is zero with fewer than two observations. Drawdown
    includes initial capital in the running peak, including on the first row.
    """
    validate_portfolio(portfolio, initial_capital)
    if not math.isfinite(risk_free_rate):
        raise ValueError("risk_free_rate must be finite")
    returns = portfolio["strategy_returns"].astype(float)
    equity = portfolio["portfolio_value"].to_numpy(dtype=float)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        annual_return = float(returns.mean() * 252)
        volatility = (
            float(returns.std() * np.sqrt(252)) if len(returns) > 1 else 0.0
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
