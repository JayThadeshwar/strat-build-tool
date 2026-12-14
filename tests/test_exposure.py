"""Verify allocation modes against independently calculated cash flows."""

import pandas as pd
import pytest

from exposure import allocate_portfolio


def test_fixed_cash_uses_constant_cash_notional() -> None:
    """Apply $50 to each unit return rather than compounding the allocation."""
    index = pd.date_range("2020-01-01", periods=3)
    portfolio = allocate_portfolio(
        pd.Series([0.0, 0.2, -0.1], index=index),
        pd.Series([0.0, 1.0, 1.0], index=index),
        100.0,
        50.0,
        "fixed_cash",
    )

    assert portfolio.index.equals(index)
    assert portfolio["portfolio_value"].tolist() == [100.0, 110.0, 105.0]
    assert portfolio["strategy_returns"].tolist() == pytest.approx(
        [0.0, 0.1, -5.0 / 110.0]
    )
    assert portfolio["position"].tolist() == pytest.approx([0, 0.5, 50 / 110])
    assert portfolio["exposure_mode"].eq("fixed_cash").all()


def test_default_proportional_mode_compounds_allocated_returns() -> None:
    """Keep the original constant fraction of equity behavior by default."""
    portfolio = allocate_portfolio(
        pd.Series([0.0, 0.2, -0.1]),
        pd.Series([0.0, 1.0, 1.0]),
        100.0,
        50.0,
    )

    assert portfolio["portfolio_value"].tolist() == pytest.approx(
        [100.0, 110.0, 104.5]
    )
    assert portfolio["strategy_returns"].tolist() == pytest.approx(
        [0, 0.1, -0.05]
    )
    assert portfolio["position"].tolist() == [0.0, 0.5, 0.5]
    assert portfolio["exposure_mode"].eq("proportional").all()


@pytest.mark.parametrize("mode", ["proportional", "fixed_cash"])
def test_unit_paths_roundtrip_without_mutating_sources(mode: str) -> None:
    """Preserve unit exposures for trade detection and alternative allocations."""
    returns = pd.Series([0.0, 0.2, -0.1])
    positions = pd.Series([0.0, 1.0, 1.0])
    original_returns = returns.copy()
    original_positions = positions.copy()

    portfolio = allocate_portfolio(returns, positions, 100.0, 50.0, mode)

    assert portfolio["unit_strategy_returns"].tolist() == [0.0, 0.2, -0.1]
    assert portfolio["unit_position"].tolist() == [0.0, 1.0, 1.0]
    pd.testing.assert_series_equal(returns, original_returns)
    pd.testing.assert_series_equal(positions, original_positions)
    portfolio.loc[0, "unit_position"] = -1.0
    pd.testing.assert_series_equal(positions, original_positions)


@pytest.mark.parametrize("mode", ["proportional", "fixed_cash"])
def test_zero_stake_keeps_cash_and_zero_exposure(mode: str) -> None:
    """Avoid trading costs or market P&L when the allocation is zero."""
    portfolio = allocate_portfolio(
        pd.Series([0.0, -0.01, 0.2]),
        pd.Series([0.0, -1.0, 1.0]),
        100.0,
        0.0,
        mode,
    )

    assert portfolio["portfolio_value"].eq(100.0).all()
    assert portfolio["strategy_returns"].eq(0.0).all()
    assert portfolio["position"].eq(0.0).all()


def test_fixed_cash_rejects_notional_exceeding_remaining_equity() -> None:
    """Reject implicit borrowing after losses instead of silently capping size."""
    with pytest.raises(ValueError, match="notional exceeds"):
        allocate_portfolio(
            pd.Series([0.0, -0.2, 0.0]),
            pd.Series([0.0, 1.0, 1.0]),
            100.0,
            100.0,
            "fixed_cash",
        )


def test_fixed_cash_applies_precomputed_entry_reversal_and_exit_fees() -> None:
    """Charge supplied unit fees once, in proportion to the fixed cash stake."""
    portfolio = allocate_portfolio(
        pd.Series([0.0, -0.001, -0.002, -0.001]),
        pd.Series([0.0, 1.0, -1.0, 0.0]),
        100.0,
        50.0,
        "fixed_cash",
    )

    assert portfolio["portfolio_value"].tolist() == pytest.approx(
        [100.0, 99.95, 99.85, 99.8]
    )
    assert portfolio["strategy_returns"].tolist() == pytest.approx(
        [0.0, -0.05 / 100.0, -0.1 / 99.95, -0.05 / 99.85]
    )


def test_fixed_cash_allows_flat_zero_pnl_after_bankruptcy() -> None:
    """Keep a bankrupt account at zero when all subsequent bars are flat."""
    portfolio = allocate_portfolio(
        pd.Series([0.0, -1.0, 0.0]),
        pd.Series([0.0, 1.0, 0.0]),
        100.0,
        100.0,
        "fixed_cash",
    )

    assert portfolio["portfolio_value"].tolist() == [100.0, 0.0, 0.0]
    assert portfolio["strategy_returns"].tolist() == [0.0, -1.0, 0.0]
    assert portfolio["position"].tolist() == [0.0, 1.0, 0.0]


@pytest.mark.parametrize("last_return, last_position", [(0.0, 1.0), (0.1, 0.0)])
def test_fixed_cash_rejects_activity_after_bankruptcy(
    last_return: float, last_position: float
) -> None:
    """Forbid renewed exposure or cash P&L once account equity reaches zero."""
    with pytest.raises(ValueError, match="after bankruptcy"):
        allocate_portfolio(
            pd.Series([0.0, -1.0, last_return]),
            pd.Series([0.0, 1.0, last_position]),
            100.0,
            100.0,
            "fixed_cash",
        )


def test_invalid_exposure_mode_is_rejected() -> None:
    """Reject unrecognized modes rather than choosing a fallback silently."""
    with pytest.raises(ValueError, match="exposure_mode"):
        allocate_portfolio(
            pd.Series([0.0]), pd.Series([0.0]), 100.0, 50.0, "bad"
        )


@pytest.mark.parametrize("column", ["returns", "positions"])
@pytest.mark.parametrize(
    "source",
    [
        pd.Series([float("inf")]),
        pd.Series([pd.NA], dtype="Float64"),
        pd.Series([1 + 2j]),
        pd.Series(["0.1"]),
        pd.Series([], dtype=float),
    ],
)
def test_invalid_unit_source_is_rejected(
    column: str, source: pd.Series
) -> None:
    """Require nonempty finite real-valued unit paths, including nullable data."""
    returns = source if column == "returns" else pd.Series([0.0])
    positions = source if column == "positions" else pd.Series([0.0])

    with pytest.raises(ValueError):
        allocate_portfolio(returns, positions, 100.0, 50.0)


def test_mismatched_source_indexes_are_rejected() -> None:
    """Require identical row labels to prevent silent cash-flow misalignment."""
    with pytest.raises(ValueError, match="identical indexes"):
        allocate_portfolio(
            pd.Series([0.0], index=[0]),
            pd.Series([0.0], index=[1]),
            100.0,
            50.0,
        )


@pytest.mark.parametrize(
    "capital, stake",
    [
        (0.0, 0.0),
        (-1.0, 0.0),
        (float("inf"), 0.0),
        (100.0, -1.0),
        (100.0, 101.0),
        (100.0, float("nan")),
    ],
)
def test_invalid_capital_or_stake_is_rejected(
    capital: float, stake: float
) -> None:
    """Require positive finite capital and a funded finite stake."""
    with pytest.raises(ValueError):
        allocate_portfolio(pd.Series([0.0]), pd.Series([0.0]), capital, stake)


@pytest.mark.parametrize("mode", ["proportional", "fixed_cash"])
def test_losses_beyond_account_equity_are_rejected(mode: str) -> None:
    """Reject negative equity instead of returning an unsupported debt path."""
    with pytest.raises(ValueError):
        allocate_portfolio(
            pd.Series([0.0, -1.1]), pd.Series([0.0, -1.0]), 100.0, 100.0, mode
        )


@pytest.mark.parametrize("mode", ["proportional", "fixed_cash"])
def test_overflowed_equity_is_rejected(mode: str) -> None:
    """Reject nonfinite output even when all source inputs are finite."""
    with pytest.raises(ValueError):
        allocate_portfolio(
            pd.Series([0.0, 2.0]), pd.Series([0.0, 1.0]), 1e308, 5e307, mode
        )
