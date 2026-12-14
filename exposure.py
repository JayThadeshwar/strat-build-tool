"""Apply proportional or fixed-cash exposure to an existing unit return path."""

import math

import numpy as np
import pandas as pd

from metric_math import validate_portfolio


def _finite_values(series: pd.Series, name: str) -> np.ndarray:
    """Extract one-dimensional finite real values from a source series."""
    if (
        not isinstance(series, pd.Series)
        or series.empty
        or not pd.api.types.is_numeric_dtype(series)
        or pd.api.types.is_complex_dtype(series)
    ):
        raise ValueError(f"{name} must be a nonempty real numeric Series")
    try:
        values = series.to_numpy(dtype=float, na_value=np.nan)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must contain finite numbers") from error
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError(f"{name} must contain finite numbers")
    return values


def allocate_portfolio(
    unit_returns: pd.Series,
    unit_position: pd.Series,
    initial_capital: float,
    stake: float,
    exposure_mode: str = "proportional",
) -> pd.DataFrame:
    """Convert unit returns and positions into actual account observations.

    Proportional mode invests a constant stake/initial-capital fraction of
    current equity. Fixed-cash mode applies stake to each unit return, then
    expresses the resulting cash P&L and notional as fractions of prior equity.
    Unit returns already include transaction costs. This helper adds no fees
    for ongoing notional rebalancing beyond those in the supplied unit path.

    Args:
        unit_returns: Finite net returns per unit of exposure allocation.
        unit_position: Finite executed unit positions on the same index.
        initial_capital: Finite positive starting equity.
        stake: Finite cash allocation between zero and initial capital.
        exposure_mode: Either "proportional" or "fixed_cash".

    Returns:
        Actual returns, equity, exposure, source unit paths, and selected mode.

    Raises:
        ValueError: Inputs are invalid, fixed notional exceeds prior equity,
            or resulting accounting is nonfinite or loses more than equity.
    """
    try:
        valid_capital = math.isfinite(initial_capital) and initial_capital > 0
        valid_stake = math.isfinite(stake) and 0 <= stake <= initial_capital
    except (TypeError, ValueError) as error:
        raise ValueError(
            "Capital and stake must be finite real numbers"
        ) from error
    if not valid_capital or not valid_stake:
        raise ValueError(
            "Capital must be positive and stake between 0 and capital"
        )
    if exposure_mode not in ("proportional", "fixed_cash"):
        raise ValueError("exposure_mode must be proportional or fixed_cash")
    returns = _finite_values(unit_returns, "unit_returns")
    positions = _finite_values(unit_position, "unit_position")
    if not unit_returns.index.equals(unit_position.index):
        raise ValueError(
            "Unit returns and positions must have identical indexes"
        )

    if exposure_mode == "proportional":
        allocation = stake / initial_capital
        with np.errstate(over="ignore", invalid="ignore"):
            actual_returns = returns * allocation
            actual_positions = positions * allocation
            equity = initial_capital * np.cumprod(1 + actual_returns)
    else:
        actual_returns = np.empty(len(returns), dtype=float)
        actual_positions = np.empty(len(returns), dtype=float)
        equity = np.empty(len(returns), dtype=float)
        prior_equity = float(initial_capital)
        for index, (unit_return, position) in enumerate(
            zip(returns, positions)
        ):
            cash_pnl = float(stake) * float(unit_return)
            notional = float(stake) * float(position)
            if not math.isfinite(cash_pnl) or not math.isfinite(notional):
                raise ValueError(
                    "Fixed-cash P&L and notional must remain finite"
                )
            if prior_equity == 0:
                if notional != 0 or cash_pnl != 0:
                    raise ValueError(
                        "Only flat, zero-P&L bars are valid after bankruptcy"
                    )
                actual_returns[index] = 0.0
                actual_positions[index] = 0.0
            else:
                if abs(notional) > prior_equity and not math.isclose(
                    abs(notional), prior_equity, rel_tol=1e-12, abs_tol=0.0
                ):
                    raise ValueError(
                        "Fixed-cash notional exceeds available equity"
                    )
                actual_returns[index] = cash_pnl / prior_equity
                actual_positions[index] = notional / prior_equity
            current_equity = prior_equity + cash_pnl
            if not math.isfinite(current_equity) or current_equity < 0:
                raise ValueError(
                    "Fixed-cash equity must remain finite and nonnegative"
                )
            equity[index] = current_equity
            prior_equity = current_equity

    portfolio = pd.DataFrame(
        {
            "unit_strategy_returns": returns,
            "unit_position": positions,
            "strategy_returns": actual_returns,
            "portfolio_value": equity,
            "position": actual_positions,
            "exposure_mode": exposure_mode,
        },
        index=unit_returns.index,
    )
    validate_portfolio(portfolio, initial_capital)
    return portfolio
