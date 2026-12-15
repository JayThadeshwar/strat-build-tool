"""Verify grid orchestration and exports using controlled offline portfolios."""

import json
import math
from pathlib import Path
from statistics import stdev

import pandas as pd
import pytest
import yfinance as yf

from backtester import Backtester
from base_strategy import TradingConfig, TradingStrategy
from data_models import DataMetadata


@pytest.fixture(autouse=True)
def synthetic_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    """Provide a validated market snapshot for orchestration tests."""
    monkeypatch.setattr(
        yf,
        "download",
        lambda *args, **kwargs: pd.DataFrame(
            {"Close": [100.0, 120.0] + [108.0] * 198},
            index=pd.bdate_range("2024-01-01", periods=200),
        ),
    )


@pytest.fixture(name="backtester")
def make_backtester() -> Backtester:
    """Return a full-stake analyzer with explicit optional metrics."""
    return Backtester(
        ticker="EXAMPLE",
        start="2024-01-01",
        end="2025-01-01",
        initial_cash=1000.0,
        stake=1000.0,
        commission=0.001,
        optional_metrics=["win_ratio"],
    )


class ControlledStrategy(TradingStrategy):
    """Supply known portfolios to test orchestration separately from signals."""

    def __init__(self, config: TradingConfig, direction: int) -> None:
        super().__init__(config)
        self.direction = direction

    def execute_trades(self) -> None:
        """Build a controlled portfolio with three nonconstant daily returns."""
        returns = [self.direction * value for value in [-0.01, 0.02, 0.01]]
        value = self.config.initial_capital
        values = []
        for daily_return in returns:
            value *= 1 + daily_return
            values.append(value)
        self.portfolio = pd.DataFrame(
            {
                "strategy_returns": returns,
                "portfolio_value": values,
                "position": [self.direction] * 3,
            }
        )


class ParameterizedControlledStrategy(ControlledStrategy):
    """Accept arbitrary custom parameter names with known portfolio returns."""

    def __init__(
        self, config: TradingConfig, direction: int = 1, **_parameters
    ) -> None:
        super().__init__(config, direction)


COLLIDING_METRICS = [
    "total_return",
    "annual_return",
    "sharpe_ratio",
    "max_drawdown",
    "volatility",
    "win_ratio",
    "sortino_ratio",
    "avg_trade_return",
    "calmar_ratio",
]


@pytest.mark.parametrize("metric", COLLIDING_METRICS)
def test_metric_parameter_collision_is_reported_as_failed_configuration(
    metric: str, backtester: Backtester
) -> None:
    """Reject overwriting any calculated metric, including hidden volatility."""
    backtester.analyzer.optional_metrics = [
        "win_ratio",
        "sortino_ratio",
        "avg_trade_return",
        "calmar_ratio",
    ]
    result = backtester.run_backtest(
        ParameterizedControlledStrategy, [{metric: 999.0}]
    )

    assert result.empty
    assert result.attrs["attempted"] == result.attrs["failed"] == 1
    assert result.attrs["succeeded"] == 0
    assert result.attrs["failures"] == [
        {
            "params": {metric: 999.0},
            "error_type": "ValueError",
            "error": (
                f"Strategy parameters collide with calculated metrics: {metric}"
            ),
        }
    ]
    assert backtester.last_failures == result.attrs["failures"]


@pytest.mark.parametrize("metric", COLLIDING_METRICS)
@pytest.mark.parametrize("invalid_first", [True, False])
def test_metric_collision_preserves_valid_ranked_results_and_exports(
    metric: str,
    invalid_first: bool,
    backtester: Backtester,
    tmp_path: Path,
) -> None:
    """Keep valid measurements and parameters even if the first row collides."""
    backtester.analyzer.optional_metrics = [
        "win_ratio",
        "sortino_ratio",
        "avg_trade_return",
        "calmar_ratio",
    ]
    valid = [{"direction": -1}, {"direction": 1}]
    invalid = [{metric: 999.0}]
    grid = invalid + valid if invalid_first else valid + invalid

    result = backtester.run_backtest(ParameterizedControlledStrategy, grid)

    assert result.columns.is_unique
    assert result["direction"].tolist() == [1, -1]
    assert result["total_return"].tolist() == pytest.approx(
        [0.99 * 1.02 * 1.01 - 1, 1.01 * 0.98 * 0.99 - 1]
    )
    expected_volatility = stdev([-0.01, 0.02, 0.01]) * math.sqrt(252)
    assert result["sharpe_ratio"].tolist() == pytest.approx(
        [
            (1.68 - 0.02) / expected_volatility,
            (-1.68 - 0.02) / expected_volatility,
        ]
    )
    assert result["win_ratio"].tolist() == pytest.approx([2 / 3, 1 / 3])
    assert "volatility" not in result.columns
    assert result.attrs["attempted"] == 3
    assert result.attrs["succeeded"] == 2
    assert result.attrs["failed"] == 1
    assert result.attrs["failures"][0]["params"] == invalid[0]

    backtester.save_backtest_results(result, "Controlled", str(tmp_path))
    exported = pd.read_csv(tmp_path / "EXAMPLE_Controlled_backtest.csv")
    pd.testing.assert_frame_equal(exported, result.reset_index(drop=True))
    snapshot = backtester.save_data_snapshot(str(tmp_path))
    metadata = json.loads(
        Path(snapshot["metadata_path"]).read_text(encoding="utf-8")
    )
    assert metadata["runs"][-1]["outcome"] == result.attrs


def test_unselected_optional_metric_name_remains_a_valid_parameter(
    backtester: Backtester,
) -> None:
    """Reserve actual calculated metrics without banning inactive names."""
    backtester.analyzer.optional_metrics = []
    result = backtester.run_backtest(
        ParameterizedControlledStrategy, [{"win_ratio": 123.0}]
    )

    assert result.columns.is_unique
    assert result.attrs["failed"] == 0
    assert result["win_ratio"].tolist() == [123.0]
    assert result["total_return"].iloc[0] == pytest.approx(
        0.99 * 1.02 * 1.01 - 1
    )


def test_grid_ranks_known_portfolios_and_keeps_parameters(
    backtester: Backtester,
) -> None:
    """Higher Sharpe ranks first with independently calculated metrics."""
    result = backtester.run_backtest(
        ControlledStrategy, [{"direction": -1}, {"direction": 1}]
    )

    assert result["direction"].tolist() == [1, -1]
    assert result.columns.tolist() == [
        "direction",
        "total_return",
        "annual_return",
        "sharpe_ratio",
        "max_drawdown",
        "win_ratio",
    ]
    winning = result.iloc[0]
    expected_annual_return = (0.02 / 3) * 252
    expected_volatility = stdev([-0.01, 0.02, 0.01]) * math.sqrt(252)
    assert winning["total_return"] == pytest.approx(0.99 * 1.02 * 1.01 - 1)
    assert winning["annual_return"] == pytest.approx(expected_annual_return)
    assert winning["sharpe_ratio"] == pytest.approx(
        (expected_annual_return - 0.02) / expected_volatility
    )
    assert winning["win_ratio"] == pytest.approx(2 / 3)
    assert result.iloc[1]["win_ratio"] == pytest.approx(1 / 3)


def test_empty_parameter_grid_returns_no_results(
    backtester: Backtester,
) -> None:
    """An empty grid performs no simulations and returns an empty table."""
    assert backtester.run_backtest(ControlledStrategy, []).empty


def test_csv_export_preserves_results_without_index(
    backtester: Backtester, tmp_path: Path
) -> None:
    """CSV exports create the requested directory and preserve table values."""
    result = backtester.run_backtest(ControlledStrategy, [{"direction": 1}])
    destination = tmp_path / "reports"
    backtester.save_backtest_results(
        result, "ControlledStrategy", output_dir=str(destination)
    )

    exported = pd.read_csv(
        destination / "EXAMPLE_ControlledStrategy_backtest.csv"
    )
    pd.testing.assert_frame_equal(exported, result.reset_index(drop=True))


def test_empty_results_do_not_create_export_directory(
    backtester: Backtester, tmp_path: Path
) -> None:
    """An empty result cannot be mistaken for an exported backtest."""
    destination = tmp_path / "empty"
    backtester.save_backtest_results(
        pd.DataFrame(), "ControlledStrategy", output_dir=str(destination)
    )

    assert not destination.exists()


@pytest.mark.parametrize(
    ("mode", "stake", "total_return", "annual_return", "drawdown"),
    [
        ("proportional", 1000.0, 0.08, 0.126, -0.1),
        ("proportional", 500.0, 0.045, 0.063, -0.05),
        ("proportional", 0.0, 0.0, 0.0, 0.0),
        ("fixed_cash", 1000.0, 0.1, (0.2 - 100 / 1200) * 1.26, -100 / 1200),
        ("fixed_cash", 500.0, 0.05, (0.1 - 50 / 1100) * 1.26, -50 / 1100),
        ("fixed_cash", 0.0, 0.0, 0.0, 0.0),
    ],
)
def test_stake_changes_executed_equity_and_all_reported_metrics(
    mode: str,
    stake: float,
    total_return: float,
    annual_return: float,
    drawdown: float,
) -> None:
    """One allocation governs returns, compounded equity, and drawdown."""

    class PrescribedStrategy(TradingStrategy):
        """Exercise real execution with two known market moves offline."""

        def generate_signals(self) -> pd.Series:
            """Hold exposure through the two market moves, then exit."""
            return pd.Series([1, 1] + [0] * 198, index=self.price_data.index)

    runner = Backtester(
        ticker="EXAMPLE",
        start="2024-01-01",
        end="2025-01-01",
        initial_cash=1000.0,
        stake=stake,
        commission=0.0,
        exposure_mode=mode,
    )
    results = runner.run_backtest(PrescribedStrategy, [{}])

    assert len(results) == 1
    metrics = results.iloc[0]
    assert metrics["total_return"] == pytest.approx(total_return)
    assert metrics["annual_return"] == pytest.approx(annual_return)
    assert metrics["max_drawdown"] == pytest.approx(drawdown)
    assert runner.config.stake == stake
    assert runner.config.exposure_mode == mode
    assert runner.analyzer.config.exposure_mode == mode


@pytest.mark.parametrize(
    ("initial_cash", "stake"),
    [
        (0.0, 0.0),
        (-1000.0, 0.0),
        (float("nan"), 0.0),
        (float("inf"), 0.0),
        (1000.0, -1.0),
        (1000.0, 1001.0),
        (1000.0, float("nan")),
        (1000.0, float("inf")),
    ],
)
def test_invalid_capital_and_stake_fail_before_running_a_grid(
    initial_cash: float, stake: float
) -> None:
    """Reject nonfinite funding, nonpositive capital, and invalid allocation."""
    with pytest.raises(ValueError):
        Backtester(
            ticker="EXAMPLE",
            start="2024-01-01",
            end="2025-01-01",
            initial_cash=initial_cash,
            stake=stake,
        )


def test_partial_grid_reports_each_failed_parameter_set(
    backtester: Backtester, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Preserve successes while exposing incomplete evaluation to callers."""
    original = ControlledStrategy.execute_trades

    def fail_negative(strategy: ControlledStrategy) -> None:
        if strategy.direction < 0:
            raise ValueError("invalid configuration")
        original(strategy)

    monkeypatch.setattr(ControlledStrategy, "execute_trades", fail_negative)
    result = backtester.run_backtest(
        ControlledStrategy, [{"direction": -1}, {"direction": 1}]
    )

    assert len(result) == 1
    assert result.attrs["attempted"] == 2
    assert result.attrs["succeeded"] == 1
    assert result.attrs["failed"] == 1
    assert result.attrs["failures"] == [
        {
            "params": {"direction": -1},
            "error_type": "ValueError",
            "error": "invalid configuration",
        }
    ]
    assert backtester.last_failures == result.attrs["failures"]
    next_result = backtester.run_backtest(
        ControlledStrategy, [{"direction": 1}]
    )
    assert next_result.attrs["failures"] == []
    assert backtester.last_failures == []
    assert result.attrs["failed"] == 1


def test_all_failed_grid_retains_failure_details(
    backtester: Backtester, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An empty result distinguishes execution failures from an empty grid."""

    def fail(strategy: ControlledStrategy) -> None:
        raise RuntimeError("simulation failed")

    monkeypatch.setattr(ControlledStrategy, "execute_trades", fail)
    result = backtester.run_backtest(ControlledStrategy, [{"direction": 1}])
    assert result.empty
    assert result.attrs["attempted"] == result.attrs["failed"] == 1
    assert result.attrs["succeeded"] == 0
    assert result.attrs["failures"][0]["error"] == "simulation failed"
    empty = backtester.run_backtest(ControlledStrategy, [])
    assert empty.attrs["attempted"] == empty.attrs["failed"] == 0
    assert empty.attrs["failures"] == []


def test_frequency_context_reaches_custom_executor_without_attrs() -> None:
    """Apply the grid factor when a custom executor supplies legacy columns."""
    runner = Backtester(
        "EXAMPLE",
        "2024-01-01",
        "2025-01-01",
        1000,
        1000,
        0,
        ["sortino_ratio", "calmar_ratio"],
        metadata=DataMetadata(interval="weekly"),
        periods_per_year=52,
    )
    result = runner.run_backtest(ControlledStrategy, [{"direction": 1}])
    assert result.attrs["succeeded"] == 1
    # Returns [-.01, .02, .01] have mean .02/3, sample variance .0007/3,
    # ending equity 1019.898, and drawdown .01 from initial capital.
    annual = 0.02 / 3 * 52
    assert result.iloc[0].to_dict() == pytest.approx(
        {
            "direction": 1,
            "total_return": 0.019898,
            "annual_return": annual,
            "sharpe_ratio": (annual - 0.02) / math.sqrt(0.0007 / 3 * 52),
            "max_drawdown": -0.01,
            "sortino_ratio": 0,
            "calmar_ratio": annual / 0.01,
        }
    )


def test_custom_executor_cannot_bypass_missing_frequency_assumption() -> None:
    """Record a failed grid even if the custom executor ignores configuration."""
    runner = Backtester(
        "EXAMPLE",
        "2024-01-01",
        "2025-01-01",
        metadata=DataMetadata(interval="weekly"),
    )
    result = runner.run_backtest(ControlledStrategy, [{"direction": 1}])
    assert result.empty
    assert result.attrs["failed"] == 1
    assert "periods_per_year" in result.attrs["failures"][0]["error"]
