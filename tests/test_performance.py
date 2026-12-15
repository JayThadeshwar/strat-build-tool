"""Check performance metrics against small, independently computed examples."""

import math
from dataclasses import asdict
from typing import Optional

import pandas as pd
import pytest

from backtester import Backtester
from base_strategy import TradingConfig
from metric_math import calculate_required_metrics
from performance import PerformanceAnalyzer


@pytest.fixture(name="mixed_portfolio")
def make_mixed_portfolio() -> pd.DataFrame:
    """Provide five observations with gains, losses, and position changes."""
    return pd.DataFrame(
        {
            "strategy_returns": [0.0, 0.1, -0.1, -0.2, 0.3],
            "portfolio_value": [100.0, 110.0, 99.0, 79.2, 102.96],
            "position": [0.0, 1.0, 1.0, -1.0, 0.0],
        },
        index=pd.date_range("2024-01-01", periods=5),
    )


def test_full_stake_required_metrics_match_hand_calculation(
    mixed_portfolio: pd.DataFrame,
) -> None:
    """Verify annualization, sample volatility, return, and peak drawdown."""
    analyzer = PerformanceAnalyzer(initial_cash=100, stake=100, commission=0)

    metrics = analyzer.analyze(mixed_portfolio)

    # Mean is 0.02; squared deviations sum to 0.148 over four degrees
    # of freedom. The peak-to-trough loss is (79.2 - 110) / 110.
    expected_volatility = math.sqrt(0.037 * 252)
    assert metrics == pytest.approx(
        {
            "total_return": 0.0296,
            "annual_return": 5.04,
            "volatility": expected_volatility,
            "sharpe_ratio": 5.02 / expected_volatility,
            "max_drawdown": -0.28,
        }
    )


def test_sortino_and_calmar_use_documented_return_conventions(
    mixed_portfolio: pd.DataFrame,
) -> None:
    """Check downside sample deviation and absolute drawdown denominators."""
    analyzer = PerformanceAnalyzer(
        initial_cash=100,
        stake=100,
        commission=0,
        optional_metrics=["sortino_ratio", "calmar_ratio"],
    )

    metrics = analyzer.analyze(mixed_portfolio)

    # Negative observations -0.1 and -0.2 have sample variance 0.005.
    assert metrics["sortino_ratio"] == pytest.approx(5.02 / math.sqrt(1.26))
    assert metrics["calmar_ratio"] == pytest.approx(18.0)


def test_win_ratio_counts_positive_days_including_flat_days_in_denominator(
    mixed_portfolio: pd.DataFrame,
) -> None:
    """Distinguish the daily win ratio from completed-trade profitability."""
    analyzer = PerformanceAnalyzer(
        initial_cash=100,
        stake=100,
        commission=0,
        optional_metrics=["win_ratio"],
    )

    metrics = analyzer.analyze(mixed_portfolio)

    assert metrics["win_ratio"] == pytest.approx(2 / 5)


def test_average_trade_return_uses_only_position_change_rows(
    mixed_portfolio: pd.DataFrame,
) -> None:
    """Verify the existing metric averages entry, reversal, and exit rows."""
    analyzer = PerformanceAnalyzer(
        initial_cash=100,
        stake=100,
        commission=0,
        optional_metrics=["avg_trade_return"],
    )

    metrics = analyzer.analyze(mixed_portfolio)

    # Position changes select 0.1, -0.2, and 0.3; the unchanged loss
    # of -0.1 is excluded. This is not a round-trip trade return.
    assert metrics["avg_trade_return"] == pytest.approx(0.2 / 3)


def test_flat_portfolio_has_zero_metrics_without_division_errors() -> None:
    """Exercise zero volatility, no downside, no trades, and no drawdown."""
    analyzer = PerformanceAnalyzer(
        initial_cash=100,
        stake=100,
        commission=0,
        optional_metrics=[
            "sortino_ratio",
            "win_ratio",
            "avg_trade_return",
            "calmar_ratio",
        ],
    )
    portfolio = pd.DataFrame(
        {
            "strategy_returns": [0.0, 0.0, 0.0],
            "portfolio_value": [100.0, 100.0, 100.0],
            "position": [0.0, 0.0, 0.0],
        }
    )

    metrics = analyzer.analyze(portfolio)

    assert metrics == pytest.approx(
        {
            "total_return": 0.0,
            "annual_return": 0.0,
            "volatility": 0.0,
            "sharpe_ratio": 0.0,
            "max_drawdown": 0.0,
            "sortino_ratio": 0.0,
            "win_ratio": 0.0,
            "avg_trade_return": 0.0,
            "calmar_ratio": 0.0,
        }
    )


def test_empty_portfolio_raises_clear_error() -> None:
    """Reject missing observations before attempting metric calculations."""
    analyzer = PerformanceAnalyzer(initial_cash=100, stake=100, commission=0)

    with pytest.raises(ValueError, match="^Empty portfolio data$"):
        analyzer.analyze(pd.DataFrame())


def test_unsupported_optional_metric_raises_clear_error() -> None:
    """Reject a misspelled metric during analyzer construction."""
    with pytest.raises(
        ValueError, match="^Unsupported optional metric: unknown$"
    ):
        PerformanceAnalyzer(
            initial_cash=100,
            stake=100,
            commission=0,
            optional_metrics=["unknown"],
        )


def test_compare_stakes_preserves_original_analyzer_stake(
    mixed_portfolio: pd.DataFrame,
) -> None:
    """Require comparisons to preserve the configuration for later analyses."""
    analyzer = PerformanceAnalyzer(initial_cash=100, stake=100, commission=0)

    analyzer.compare_stakes(mixed_portfolio, stakes=[20, 50])

    assert analyzer.stake == 100


def test_single_negative_observation_has_finite_sortino() -> None:
    """Require a finite sparse-downside result without prescribing its value."""
    analyzer = PerformanceAnalyzer(
        initial_cash=100,
        stake=100,
        commission=0,
        optional_metrics=["sortino_ratio"],
    )
    portfolio = pd.DataFrame(
        {
            "strategy_returns": [0.0, -0.1, 0.2],
            "portfolio_value": [100.0, 90.0, 108.0],
            "position": [0.0, 1.0, 1.0],
        }
    )

    metrics = analyzer.analyze(portfolio)

    assert math.isfinite(metrics["sortino_ratio"])


def test_single_observation_has_zero_sample_volatility_and_finite_metrics() -> (
    None
):
    """Use zero volatility when one observation cannot estimate deviation."""
    analyzer = PerformanceAnalyzer(
        initial_cash=100,
        stake=100,
        commission=0,
        optional_metrics=["sortino_ratio", "calmar_ratio"],
    )
    portfolio = pd.DataFrame(
        {
            "strategy_returns": [0.1],
            "portfolio_value": [110.0],
            "position": [1.0],
        }
    )

    metrics = analyzer.analyze(portfolio)

    assert metrics == pytest.approx(
        {
            "total_return": 0.1,
            "annual_return": 25.2,
            "volatility": 0.0,
            "sharpe_ratio": 0.0,
            "max_drawdown": 0.0,
            "sortino_ratio": 0.0,
            "calmar_ratio": 0.0,
        }
    )


def test_initial_loss_drawdown_includes_initial_capital_peak() -> None:
    """Count a loss on the first observation in drawdown and Calmar metrics."""
    analyzer = PerformanceAnalyzer(
        initial_cash=100,
        stake=100,
        commission=0,
        optional_metrics=["calmar_ratio"],
    )
    portfolio = pd.DataFrame(
        {
            "strategy_returns": [-0.1, 0.0],
            "portfolio_value": [90.0, 90.0],
            "position": [1.0, 1.0],
        }
    )

    metrics = analyzer.analyze(portfolio)

    assert metrics["max_drawdown"] == pytest.approx(-0.1)
    assert metrics["calmar_ratio"] == pytest.approx(-126.0)


@pytest.mark.parametrize(
    "column", ["strategy_returns", "portfolio_value", "position"]
)
@pytest.mark.parametrize(
    "invalid_value", [math.nan, math.inf, -math.inf], ids=["nan", "inf", "-inf"]
)
def test_nonfinite_portfolio_values_raise_value_error(
    mixed_portfolio: pd.DataFrame, column: str, invalid_value: float
) -> None:
    """Reject nonfinite accounting inputs instead of silently skipping rows."""
    analyzer = PerformanceAnalyzer(initial_cash=100, stake=100, commission=0)
    mixed_portfolio.loc[mixed_portfolio.index[2], column] = invalid_value

    with pytest.raises(ValueError):
        analyzer.analyze(mixed_portfolio)


def test_analyzer_uses_actual_returns_without_applying_stake_again(
    mixed_portfolio: pd.DataFrame,
) -> None:
    """Avoid double-scaling returns already calculated during execution."""
    analyzer = PerformanceAnalyzer(
        initial_cash=100,
        stake=50,
        commission=0,
        optional_metrics=[
            "sortino_ratio",
            "win_ratio",
            "avg_trade_return",
            "calmar_ratio",
        ],
    )

    metrics = analyzer.analyze(mixed_portfolio)

    expected_volatility = math.sqrt(0.037 * 252)
    assert metrics == pytest.approx(
        {
            "total_return": 0.0296,
            "annual_return": 5.04,
            "volatility": expected_volatility,
            "sharpe_ratio": 5.02 / expected_volatility,
            "max_drawdown": -0.28,
            "sortino_ratio": 5.02 / math.sqrt(1.26),
            "win_ratio": 2 / 5,
            "avg_trade_return": 0.2 / 3,
            "calmar_ratio": 18.0,
        }
    )


def test_compare_stakes_rebuilds_equity_without_mutating_inputs() -> None:
    """Recompound each exposure and preserve caller state and scenario order."""
    analyzer = PerformanceAnalyzer(initial_cash=100, stake=25, commission=0)
    portfolio = pd.DataFrame(
        {
            "strategy_returns": [0.0, 0.1, -0.2],
            "portfolio_value": [100.0, 110.0, 88.0],
            "position": [0.0, 1.0, 1.0],
        }
    )
    original = portfolio.copy(deep=True)

    result = analyzer.compare_stakes(portfolio, stakes=[0, 50, 100])
    reverse = analyzer.compare_stakes(portfolio, stakes=[100, 50, 0])

    assert result["total_return"].tolist() == pytest.approx([0, -0.055, -0.12])
    assert result["annual_return"].tolist() == pytest.approx([0, -4.2, -8.4])
    assert result["max_drawdown"].tolist() == pytest.approx([0, -0.1, -0.2])
    pd.testing.assert_frame_equal(
        result, reverse.iloc[::-1].reset_index(drop=True)
    )
    pd.testing.assert_frame_equal(portfolio, original)
    assert analyzer.stake == 25


def test_compare_stakes_uses_explicit_source_stake_for_external_returns() -> (
    None
):
    """Recover unit exposure from a declared externally allocated portfolio."""
    analyzer = PerformanceAnalyzer(initial_cash=100, stake=100, commission=0)
    portfolio = pd.DataFrame(
        {
            "strategy_returns": [0.0, 0.05, -0.1],
            "portfolio_value": [100.0, 105.0, 94.5],
            "position": [0.0, 0.5, 0.5],
        }
    )

    result = analyzer.compare_stakes(portfolio, stakes=[100], source_stake=50)

    assert result.iloc[0]["total_return"] == pytest.approx(-0.12)


def test_compare_stakes_uses_unit_columns_from_zero_stake_run() -> None:
    """Allow comparisons from zero allocation without dividing by zero."""
    analyzer = PerformanceAnalyzer(initial_cash=100, stake=0, commission=0)
    portfolio = pd.DataFrame(
        {
            "strategy_returns": [0.0, 0.0, 0.0],
            "portfolio_value": [100.0, 100.0, 100.0],
            "position": [0.0, 0.0, 0.0],
            "unit_strategy_returns": [0.0, 0.1, -0.2],
            "unit_position": [0.0, 1.0, 1.0],
        }
    )

    result = analyzer.compare_stakes(portfolio, stakes=[50, 100])

    assert result["total_return"].tolist() == pytest.approx([-0.055, -0.12])
    assert analyzer.stake == 0


@pytest.mark.parametrize("source_stake", [0, -1, 101, math.nan, math.inf])
def test_compare_stakes_rejects_invalid_source_stake(
    mixed_portfolio: pd.DataFrame, source_stake: float
) -> None:
    """Require a positive, finite source allocation within initial capital."""
    analyzer = PerformanceAnalyzer(initial_cash=100, stake=100, commission=0)

    with pytest.raises(ValueError):
        analyzer.compare_stakes(
            mixed_portfolio, stakes=[50], source_stake=source_stake
        )


@pytest.mark.parametrize("stake", [-1, 101, math.nan, math.inf])
def test_compare_stakes_rejects_invalid_target_stake(
    mixed_portfolio: pd.DataFrame, stake: float
) -> None:
    """Reject invalid scenarios before calculating misleading returns."""
    analyzer = PerformanceAnalyzer(initial_cash=100, stake=100, commission=0)

    with pytest.raises(ValueError):
        analyzer.compare_stakes(mixed_portfolio, stakes=[stake])


def test_analyzer_rejects_equity_inconsistent_with_returns(
    mixed_portfolio: pd.DataFrame,
) -> None:
    """Keep portfolio-based and return-based metrics on one accounting basis."""
    analyzer = PerformanceAnalyzer(initial_cash=100, stake=100, commission=0)
    mixed_portfolio.loc[mixed_portfolio.index[-1], "portfolio_value"] = 999

    with pytest.raises(ValueError):
        analyzer.analyze(mixed_portfolio)


def test_analyzer_accepts_exact_bankruptcy_without_nonfinite_metrics() -> None:
    """Permit zero equity after a minus-one return while retaining finite
    output.
    """
    analyzer = PerformanceAnalyzer(initial_cash=100, stake=100, commission=0)
    portfolio = pd.DataFrame(
        {
            "strategy_returns": [0.0, -1.0, 0.0],
            "portfolio_value": [100.0, 0.0, 0.0],
            "position": [0.0, 1.0, 0.0],
        }
    )

    metrics = analyzer.analyze(portfolio)

    assert metrics["total_return"] == -1
    assert metrics["max_drawdown"] == -1
    assert all(math.isfinite(value) for value in metrics.values())


@pytest.mark.parametrize(
    "column", ["strategy_returns", "portfolio_value", "position"]
)
def test_analyzer_rejects_numeric_strings(
    mixed_portfolio: pd.DataFrame, column: str
) -> None:
    """Require real numeric columns instead of implicit string coercion."""
    analyzer = PerformanceAnalyzer(initial_cash=100, stake=100, commission=0)
    mixed_portfolio[column] = mixed_portfolio[column].astype(str)

    with pytest.raises(ValueError, match=column):
        analyzer.analyze(mixed_portfolio)


def test_analyzer_uses_explicit_risk_free_rate(
    mixed_portfolio: pd.DataFrame,
) -> None:
    """Apply the configured rate to both Sharpe and Sortino numerators."""
    analyzer = PerformanceAnalyzer(
        initial_cash=100,
        stake=100,
        commission=0,
        optional_metrics=["sortino_ratio"],
        risk_free_rate=0.04,
    )

    metrics = analyzer.analyze(mixed_portfolio)

    assert metrics["sharpe_ratio"] == pytest.approx(5 / math.sqrt(9.324))
    assert metrics["sortino_ratio"] == pytest.approx(5 / math.sqrt(1.26))


def test_analyzer_revalidates_mutated_configuration(
    mixed_portfolio: pd.DataFrame,
) -> None:
    """Reject invalid configuration even when changed after construction."""
    analyzer = PerformanceAnalyzer(initial_cash=100, stake=100, commission=0)
    analyzer.config.initial_capital = 0

    with pytest.raises(ValueError):
        analyzer.analyze(mixed_portfolio)


@pytest.mark.parametrize("column", ["unit_strategy_returns", "unit_position"])
def test_compare_stakes_rejects_nonfinite_unit_metadata(
    mixed_portfolio: pd.DataFrame, column: str
) -> None:
    """Validate reconstruction metadata even when current equity is valid."""
    analyzer = PerformanceAnalyzer(initial_cash=100, stake=100, commission=0)
    mixed_portfolio["unit_strategy_returns"] = mixed_portfolio[
        "strategy_returns"
    ]
    mixed_portfolio["unit_position"] = mixed_portfolio["position"]
    mixed_portfolio.loc[mixed_portfolio.index[1], column] = math.nan

    with pytest.raises(ValueError):
        analyzer.compare_stakes(mixed_portfolio, stakes=[50])


def test_analyzer_rejects_nonfinite_metric_overflow() -> None:
    """Reject finite inputs whose sample variance overflows during analysis."""
    analyzer = PerformanceAnalyzer(initial_cash=100, stake=100, commission=0)
    portfolio = pd.DataFrame(
        {
            "strategy_returns": [1e200, 0.0],
            "portfolio_value": [1e202, 1e202],
            "position": [1.0, 1.0],
        }
    )

    with pytest.raises(ValueError, match="finite"):
        analyzer.analyze(portfolio)


def test_compare_stakes_fixed_cash_rebuilds_zero_half_and_full_scenarios() -> (
    None
):
    """Keep stake amounts fixed as equity grows and preserve caller state."""
    analyzer = PerformanceAnalyzer(initial_cash=100, stake=25, commission=0)
    portfolio = pd.DataFrame(
        {
            "strategy_returns": [0.0, 0.1, 20 / 110],
            "portfolio_value": [100.0, 110.0, 130.0],
            "position": [0.0, 1.0, 100 / 110],
            "unit_strategy_returns": [0.0, 0.1, 0.2],
            "unit_position": [0.0, 1.0, 1.0],
            "exposure_mode": ["fixed_cash"] * 3,
        }
    )
    original = portfolio.copy(deep=True)

    result = analyzer.compare_stakes(portfolio, stakes=[0, 50, 100])
    reverse = analyzer.compare_stakes(portfolio, stakes=[100, 50, 0])

    assert result["total_return"].tolist() == pytest.approx([0, 0.15, 0.3])
    pd.testing.assert_frame_equal(
        result, reverse.iloc[::-1].reset_index(drop=True)
    )
    pd.testing.assert_frame_equal(portfolio, original)
    assert analyzer.stake == 25
    assert analyzer.config.exposure_mode == "proportional"
    assert "exposure_mode" not in result


def test_compare_stakes_fixed_cash_recovers_zero_source_unit_metadata() -> None:
    """Allow fixed-cash reconstruction from a zero-allocation engine run."""
    analyzer = PerformanceAnalyzer(
        initial_cash=100, stake=0, commission=0, exposure_mode="fixed_cash"
    )
    portfolio = pd.DataFrame(
        {
            "strategy_returns": [0.0, 0.0, 0.0],
            "portfolio_value": [100.0, 100.0, 100.0],
            "position": [0.0, 0.0, 0.0],
            "unit_strategy_returns": [0.0, 0.1, 0.2],
            "unit_position": [0.0, 1.0, 1.0],
            "exposure_mode": ["fixed_cash"] * 3,
        }
    )

    result = analyzer.compare_stakes(portfolio, stakes=[50, 100])

    assert result["total_return"].tolist() == pytest.approx([0.15, 0.3])
    assert analyzer.stake == 0


@pytest.mark.parametrize("include_mode", [True, False])
def test_compare_stakes_recovers_external_fixed_cash_source(
    include_mode: bool,
) -> None:
    """Recover unit returns using prior equity and the declared cash stake."""
    analyzer = PerformanceAnalyzer(
        initial_cash=100,
        stake=100,
        commission=0,
        exposure_mode="fixed_cash",
    )
    portfolio = pd.DataFrame(
        {
            "strategy_returns": [0.0, 0.05, 10 / 105],
            "portfolio_value": [100.0, 105.0, 115.0],
            "position": [0.0, 0.5, 50 / 105],
        }
    )
    if include_mode:
        portfolio["exposure_mode"] = "fixed_cash"

    result = analyzer.compare_stakes(
        portfolio, stakes=[0, 50, 100], source_stake=50
    )

    assert result["total_return"].tolist() == pytest.approx([0, 0.15, 0.3])


def test_fixed_cash_source_can_target_proportional_scenarios() -> None:
    """Use source mode for reconstruction and the override for allocation."""
    analyzer = PerformanceAnalyzer(initial_cash=100, stake=100, commission=0)
    portfolio = pd.DataFrame(
        {
            "strategy_returns": [0.0, 0.05, 10 / 105],
            "portfolio_value": [100.0, 105.0, 115.0],
            "position": [0.0, 0.5, 50 / 105],
            "exposure_mode": ["fixed_cash"] * 3,
        }
    )

    result = analyzer.compare_stakes(
        portfolio,
        stakes=[50, 100],
        source_stake=50,
        exposure_mode="proportional",
    )

    assert result["total_return"].tolist() == pytest.approx([0.155, 0.32])


def test_proportional_source_can_target_fixed_cash_scenarios() -> None:
    """Avoid treating proportional source returns as fixed-cash observations."""
    analyzer = PerformanceAnalyzer(initial_cash=100, stake=100, commission=0)
    portfolio = pd.DataFrame(
        {
            "strategy_returns": [0.0, 0.05, 0.1],
            "portfolio_value": [100.0, 105.0, 115.5],
            "position": [0.0, 0.5, 0.5],
            "exposure_mode": ["proportional"] * 3,
        }
    )

    result = analyzer.compare_stakes(
        portfolio,
        stakes=[50, 100],
        source_stake=50,
        exposure_mode="fixed_cash",
    )

    assert result["total_return"].tolist() == pytest.approx([0.15, 0.3])


@pytest.mark.parametrize(
    "modes",
    [
        [
            "fixed_cash",
            "proportional",
            "fixed_cash",
            "fixed_cash",
            "fixed_cash",
        ],
        ["unknown"] * 5,
        [None] * 5,
    ],
)
def test_compare_stakes_rejects_invalid_source_mode_even_with_override(
    mixed_portfolio: pd.DataFrame,
    modes: list,
) -> None:
    """Do not let a target override conceal malformed source mode metadata."""
    analyzer = PerformanceAnalyzer(initial_cash=100, stake=100, commission=0)
    mixed_portfolio["exposure_mode"] = modes

    with pytest.raises(ValueError, match="exposure_mode"):
        analyzer.compare_stakes(
            mixed_portfolio, stakes=[50], exposure_mode="proportional"
        )


def test_compare_stakes_rejects_unknown_target_mode(
    mixed_portfolio: pd.DataFrame,
) -> None:
    """Reject unknown target modes without silently selecting a default."""
    analyzer = PerformanceAnalyzer(initial_cash=100, stake=100, commission=0)

    with pytest.raises(ValueError, match="exposure_mode"):
        analyzer.compare_stakes(
            mixed_portfolio, stakes=[50], exposure_mode="unknown"
        )


@pytest.mark.parametrize("include_unit_position", [True, False])
def test_fixed_cash_average_trade_return_ignores_equity_fraction_drift(
    include_unit_position: bool,
) -> None:
    """Do not mistake a changing equity denominator for a new strategy trade."""
    analyzer = PerformanceAnalyzer(
        initial_cash=100,
        stake=50,
        commission=0,
        optional_metrics=["avg_trade_return"],
    )
    portfolio = pd.DataFrame(
        {
            "strategy_returns": [0.0, 0.05, -10 / 105],
            "portfolio_value": [100.0, 105.0, 95.0],
            "position": [0.0, 0.5, 50 / 105],
            "exposure_mode": ["fixed_cash"] * 3,
        }
    )
    if include_unit_position:
        portfolio["unit_position"] = [0.0, 1.0, 1.0]

    metrics = analyzer.analyze(portfolio)

    assert metrics["avg_trade_return"] == pytest.approx(0.05)


@pytest.mark.parametrize(
    "factor,annual",
    [(252, 5.04), (365, 7.30), (52, 1.04), (19656, 393.12), (0.5, 0.01)],
)
def test_explicit_frequency_formulas(
    mixed_portfolio: pd.DataFrame, factor: float, annual: float
) -> None:
    """Pin annualized metrics to independent sample and downside variances."""
    analyzer = PerformanceAnalyzer(
        100,
        50,
        0,
        ["sortino_ratio", "calmar_ratio", "win_ratio", "avg_trade_return"],
        periods_per_year=factor,
    )
    expected = {
        "total_return": 0.0296,
        "annual_return": annual,
        "volatility": math.sqrt(0.037 * factor),
        "sharpe_ratio": (annual - 0.02) / math.sqrt(0.037 * factor),
        "max_drawdown": -0.28,
    }
    assert calculate_required_metrics(
        mixed_portfolio, 100, 0.02, periods_per_year=factor
    ) == pytest.approx(expected)
    expected.update(
        sortino_ratio=(annual - 0.02) / math.sqrt(0.005 * factor),
        calmar_ratio=annual / 0.28,
        win_ratio=0.4,
        avg_trade_return=0.2 / 3,
    )
    assert analyzer.analyze(mixed_portfolio) == pytest.approx(expected)


@pytest.mark.parametrize(
    "factor", [True, False, "52", 0, -1, math.nan, math.inf, -math.inf, 1j]
)
def test_invalid_frequency_rejected_at_all_entry_points(
    mixed_portfolio: pd.DataFrame, factor: object
) -> None:
    """Reject invalid factors consistently, including recorded portfolio values."""
    for constructor in (
        lambda: TradingConfig(periods_per_year=factor),
        lambda: PerformanceAnalyzer(100, 100, 0, periods_per_year=factor),
        lambda: Backtester(periods_per_year=factor),
        lambda: calculate_required_metrics(
            mixed_portfolio, 100, 0.02, periods_per_year=factor
        ),
    ):
        with pytest.raises(ValueError, match="periods_per_year"):
            constructor()
    mixed_portfolio.attrs["analysis_settings"] = {"periods_per_year": factor}
    with pytest.raises(ValueError, match="periods_per_year"):
        PerformanceAnalyzer(100, 100, 0).analyze(mixed_portfolio)


@pytest.mark.parametrize("interval", [None, "1d", "daily", " DAILY "])
def test_daily_or_absent_context_retains_default(
    mixed_portfolio: pd.DataFrame, interval: Optional[str]
) -> None:
    """Only documented daily vocabulary permits the legacy default."""
    mixed_portfolio.attrs["analysis_settings"] = {"interval": interval}
    assert PerformanceAnalyzer(100, 100, 0).analyze(mixed_portfolio)[
        "annual_return"
    ] == pytest.approx(5.04)


@pytest.mark.parametrize("interval", ["5m", "1wk", "unknown", ""])
def test_nondaily_context_requires_explicit_or_recorded_factor(
    mixed_portfolio: pd.DataFrame, interval: str
) -> None:
    """Never infer a market calendar from interval labels."""
    mixed_portfolio.attrs["analysis_settings"] = {"interval": interval}
    analyzer = PerformanceAnalyzer(100, 100, 0)
    with pytest.raises(ValueError, match="periods_per_year"):
        analyzer.analyze(mixed_portfolio)
    with pytest.raises(ValueError, match="periods_per_year"):
        analyzer.compare_stakes(mixed_portfolio, [50])
    assert PerformanceAnalyzer(100, 100, 0, periods_per_year=52).analyze(
        mixed_portfolio
    )["annual_return"] == pytest.approx(1.04)
    mixed_portfolio.attrs["analysis_settings"]["periods_per_year"] = 365
    assert analyzer.analyze(mixed_portfolio)["annual_return"] == pytest.approx(
        7.30
    )


def test_factor_precedence_and_stake_context_are_pure(
    mixed_portfolio: pd.DataFrame,
) -> None:
    """Inherit per call, preserve inputs, and reject conflicting replays."""
    mixed_portfolio.attrs["analysis_settings"] = {
        "interval": "weekly",
        "periods_per_year": 52,
        "annualization_legacy_default": False,
    }
    original = mixed_portfolio.copy(deep=True)
    analyzer = PerformanceAnalyzer(
        100, 100, 0, ["sortino_ratio", "calmar_ratio"]
    )
    config = asdict(analyzer.config)
    comparison = analyzer.compare_stakes(mixed_portfolio, [0, 50, 100])
    assert comparison["annual_return"].tolist() == pytest.approx(
        [0, 0.52, 1.04]
    )
    assert comparison.iloc[1]["sortino_ratio"] == pytest.approx(
        0.50 / math.sqrt(0.00125 * 52)
    )
    assert comparison.iloc[1]["calmar_ratio"] == pytest.approx(0.52 / 0.145)
    matching = PerformanceAnalyzer(100, 100, 0, periods_per_year=52)
    assert matching.analyze(mixed_portfolio)["annual_return"] == pytest.approx(
        1.04
    )
    conflicting = PerformanceAnalyzer(100, 100, 0, periods_per_year=252)
    with pytest.raises(ValueError, match="conflict"):
        conflicting.analyze(mixed_portfolio)
    with pytest.raises(ValueError, match="conflict"):
        conflicting.compare_stakes(mixed_portfolio, [50])
    assert analyzer.config.periods_per_year is None
    assert asdict(analyzer.config) == config
    pd.testing.assert_frame_equal(mixed_portfolio, original)
    assert mixed_portfolio.attrs == original.attrs
    legacy = mixed_portfolio.copy(deep=True)
    legacy.attrs.clear()
    assert analyzer.analyze(legacy)["annual_return"] == pytest.approx(5.04)


@pytest.mark.parametrize(
    "returns,equity,annual,drawdown",
    [
        ([0.1], [110], 5.2, 0),
        ([0, 0], [100, 100], 0, 0),
        ([0, -0.1, 0.2], [100, 90, 108], 52 / 30, -0.1),
    ],
)
def test_frequency_preserves_small_sample_rules(
    returns: list, equity: list, annual: float, drawdown: float
) -> None:
    """Preserve zero denominators and sparse downside at nondefault frequency."""
    portfolio = pd.DataFrame(
        {
            "strategy_returns": returns,
            "portfolio_value": equity,
            "position": [1.0] * len(returns),
        }
    )
    metrics = PerformanceAnalyzer(
        100, 100, 0, ["sortino_ratio", "calmar_ratio"], periods_per_year=52
    ).analyze(portfolio)
    assert metrics["annual_return"] == pytest.approx(annual)
    assert metrics["sortino_ratio"] == 0
    assert metrics["max_drawdown"] == pytest.approx(drawdown)
    if drawdown == 0:
        assert metrics["calmar_ratio"] == 0
        assert metrics["volatility"] == 0
        assert metrics["sharpe_ratio"] == 0


def test_frequency_overflow_is_rejected() -> None:
    """A finite factor must still produce finite annualized results."""
    portfolio = pd.DataFrame(
        {
            "strategy_returns": [2.0, 2.0],
            "portfolio_value": [300.0, 900.0],
            "position": [1.0, 1.0],
        }
    )
    with pytest.raises(ValueError, match="finite"):
        PerformanceAnalyzer(100, 100, 0, periods_per_year=1e308).analyze(
            portfolio
        )
