"""Protect independent strategy interfaces, signed units, and explicit routing."""

import json
from dataclasses import FrozenInstanceError, asdict
from pathlib import Path
from typing import Optional, Type, Union, get_type_hints

import numpy as np
import pandas as pd
import pytest

from backtester import Backtester
from base_strategy import TradingConfig, TradingStrategy
from data_models import OHLCVBar
from event_strategy import (
    CashTarget,
    EventConfig,
    EventDrivenStrategy,
    ExecutionMode,
    ExposureTarget,
    RebalancePolicy,
    StopActivationPolicy,
    StopConflictPolicy,
    StopRebasePolicy,
    StrategyDecision,
)
from strategies.ema_strategy import EMAStrategy
from strategies.ma_strategy import SimpleMAStrategy


class HoldStrategy(EventDrivenStrategy):
    """An event strategy needs only the completed-bar callback."""

    def on_bar(
        self, bar: OHLCVBar, state: object
    ) -> Optional[StrategyDecision]:
        """Keep the instruction active without submitting another decision."""
        return None


INVALID_SCALARS = [
    True,
    False,
    np.bool_(True),
    float("nan"),
    float("inf"),
    -float("inf"),
    "0.5",
    None,
    0.5j,
    [0.5],
    np.array(0.5),
    np.array([0.5]),
]


@pytest.mark.parametrize("target_class", [ExposureTarget, CashTarget])
@pytest.mark.parametrize("value", INVALID_SCALARS)
def test_targets_reject_nonfinite_nonreal_and_boolean_values(
    target_class: Union[Type[ExposureTarget], Type[CashTarget]], value: object
) -> None:
    """Reject coercion and mutable containers even when they hold one value."""
    with pytest.raises(ValueError, match="finite real"):
        target_class(value)


@pytest.mark.parametrize("fraction", [-1.0001, 1.0001])
def test_fraction_rejects_leverage(fraction: float) -> None:
    """Exposure targets cannot request more than full long or short equity."""
    with pytest.raises(ValueError, match=r"\[-1, 1\]"):
        ExposureTarget(fraction)


@pytest.mark.parametrize("value", [-1, -0.5, 0, 0.5, 1, np.float64(0.25)])
def test_signed_target_units_are_preserved(value: float) -> None:
    """Zero requests flat and a negative target requests short exposure."""
    assert ExposureTarget(value).fraction == value
    assert CashTarget(value * 100_000).amount == value * 100_000


def test_cash_target_defers_funding_to_execution() -> None:
    """No account-independent cap or implicit legacy stake changes notional."""
    assert CashTarget(1e12).amount == 1e12
    assert CashTarget(-1e12).amount == -1e12


@pytest.mark.parametrize("target", [None, 0.5, {}, {"fraction": 0.5}])
def test_decision_requires_an_explicit_typed_target(target: object) -> None:
    """A bare number or dictionary must never acquire implicit sizing units."""
    with pytest.raises(TypeError, match="target"):
        StrategyDecision(target)


@pytest.mark.parametrize("target", [ExposureTarget(0.5), CashTarget(-50_000)])
def test_decision_and_nested_target_are_frozen(
    target: Union[ExposureTarget, CashTarget],
) -> None:
    """Neither replacing a target nor editing its nested value is allowed."""
    decision = StrategyDecision(target)
    with pytest.raises(FrozenInstanceError):
        decision.target = CashTarget(0)
    field = "fraction" if isinstance(target, ExposureTarget) else "amount"
    with pytest.raises(FrozenInstanceError):
        setattr(decision.target, field, 0)
    assert decision.target == target


def test_event_contract_has_no_full_frame_or_signal_requirement() -> None:
    """Instantiate callbacks without a vectorized base, loader, or signals."""
    strategy = HoldStrategy()
    assert not isinstance(strategy, TradingStrategy)
    assert not hasattr(strategy, "load_data")
    assert not hasattr(strategy, "generate_signals")
    assert not hasattr(strategy, "price_data")
    assert isinstance(strategy.config, EventConfig)
    assert (
        strategy.on_bar(OHLCVBar(pd.Timestamp("2026-01-01"), 100), None) is None
    )
    with pytest.raises(TypeError, match="abstract"):
        # Deliberately exercise Python's runtime abstract-method guard.
        EventDrivenStrategy()  # pylint: disable=abstract-class-instantiated


def test_deferred_state_annotation_can_be_resolved_explicitly() -> None:
    """Task 1 declares an opaque state without importing a nonexistent module."""

    class FutureTradingState:
        """Stand in for Task 2's concrete immutable state for introspection."""

    annotations = get_type_hints(
        EventDrivenStrategy.on_bar,
        localns={"TradingState": FutureTradingState},
    )
    assert annotations["state"] is FutureTradingState
    assert annotations["bar"] is OHLCVBar
    assert annotations["return"] == Optional[StrategyDecision]


def test_event_config_defaults_and_independence() -> None:
    """Event settings contain no stake or legacy exposure-mode multiplier."""
    config = EventConfig()
    assert config.initial_capital == 100_000
    assert config.transaction_cost_bps == 0.1
    assert config.risk_free_rate == 0.02
    assert config.periods_per_year is None
    assert config.rebalance_policy is RebalancePolicy.EVERY_BAR
    assert config.stop_conflict_policy is StopConflictPolicy.STOP_FIRST
    assert "stake" not in asdict(config)
    assert "exposure_mode" not in asdict(config)
    with pytest.raises(FrozenInstanceError):
        config.rebalance_policy = RebalancePolicy.ON_DECISION
    assert HoldStrategy(config).config == config
    with pytest.raises(TypeError, match="EventConfig"):
        HoldStrategy(TradingConfig())


@pytest.mark.parametrize(
    "field, value",
    [
        ("initial_capital", 0),
        ("initial_capital", -1),
        ("transaction_cost_bps", -1),
        ("periods_per_year", 0),
        ("periods_per_year", -1),
    ]
    + [
        (field, value)
        for field in (
            "initial_capital",
            "transaction_cost_bps",
            "risk_free_rate",
            "periods_per_year",
        )
        for value in INVALID_SCALARS
        if value is not None or field != "periods_per_year"
    ],
)
def test_event_config_validates_common_numeric_settings(
    field: str, value: object
) -> None:
    """Keep positive funding/frequency and nonnegative fees, without coercion."""
    with pytest.raises(ValueError):
        EventConfig(**{field: value})


@pytest.mark.parametrize(
    "field, value",
    [
        ("rebalance_policy", "every_bar"),
        ("rebalance_policy", StopConflictPolicy.STOP_FIRST),
        ("stop_conflict_policy", "stop_first"),
        ("stop_conflict_policy", RebalancePolicy.EVERY_BAR),
        ("rebalance_policy", None),
        ("stop_conflict_policy", True),
    ],
)
def test_event_config_requires_policy_enum_instances(
    field: str, value: object
) -> None:
    """Reject strings and members of the wrong enum before any execution."""
    with pytest.raises(TypeError, match=field):
        EventConfig(**{field: value})


def test_alternative_policies_and_common_settings() -> None:
    """Accept explicit alternatives, fractional frequency, zero fees and rates."""
    config = EventConfig(
        initial_capital=1000,
        transaction_cost_bps=0,
        risk_free_rate=-0.01,
        periods_per_year=52.5,
        rebalance_policy=RebalancePolicy.ON_DECISION,
        stop_conflict_policy=StopConflictPolicy.TARGET_FIRST,
    )
    assert config.rebalance_policy.value == "on_decision"
    assert config.stop_conflict_policy.value == "target_first"
    assert config.periods_per_year == 52.5


@pytest.fixture(name="runner")
def make_runner() -> Backtester:
    """Use flat synthetic closes with sufficient legacy loader history."""
    return Backtester(
        price_data=pd.DataFrame(
            {"date": pd.date_range("2026-01-01", periods=200), "close": 100.0}
        )
    )


@pytest.mark.parametrize("strategy_class", [SimpleMAStrategy, EMAStrategy])
def test_legacy_strategies_need_no_callback_and_default_route_is_unchanged(
    strategy_class: Type[TradingStrategy], runner: Backtester
) -> None:
    """Both default and explicit vectorized runs retain zero flat-price return."""
    assert not hasattr(strategy_class(), "on_bar")
    original = runner.run_backtest(strategy_class, [{}])
    explicit = runner.run_backtest(
        strategy_class, [{}], execution_mode=ExecutionMode.VECTORIZED
    )
    pd.testing.assert_frame_equal(original, explicit)
    assert original.attrs == explicit.attrs
    assert original.attrs["succeeded"] == 1
    assert original.iloc[0]["total_return"] == 0


@pytest.mark.parametrize(
    "mode", ["on_bar", "vectorized", None, True, 0, RebalancePolicy.EVERY_BAR]
)
def test_execution_mode_requires_enum_even_for_empty_grid(
    mode: object, runner: Backtester
) -> None:
    """Invalid public options cannot silently default or disappear in a grid."""
    with pytest.raises(TypeError, match="execution_mode"):
        runner.run_backtest(SimpleMAStrategy, [], execution_mode=mode)


@pytest.mark.parametrize(
    "strategy_class, mode, error_type, message",
    [
        (HoldStrategy, ExecutionMode.ON_BAR, None, ""),
        (
            HoldStrategy,
            ExecutionMode.VECTORIZED,
            "TypeError",
            "TradingStrategy",
        ),
        (
            SimpleMAStrategy,
            ExecutionMode.ON_BAR,
            "TypeError",
            "EventDrivenStrategy",
        ),
    ],
)
def test_wrong_or_unsupported_routes_report_every_grid_failure(
    strategy_class: Union[Type[TradingStrategy], Type[EventDrivenStrategy]],
    mode: ExecutionMode,
    error_type: Optional[str],
    message: str,
    runner: Backtester,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Correct event routing runs; wrong routes fail before construction/loading."""
    if error_type is None:
        # Task 3 replaces the temporary not-implemented contract with real
        # dispatch; the wrong-route assertions below remain unchanged.
        event_runner = Backtester(
            price_data=pd.DataFrame(
                {
                    "date": pd.date_range("2026-01-01", periods=200),
                    "open": 100.0,
                    "close": 100.0,
                }
            )
        )
        result = event_runner.run_backtest(
            strategy_class, [{}, {}], execution_mode=mode
        )
        assert result.attrs["attempted"] == result.attrs["succeeded"] == 2
        assert result.attrs["failed"] == 0
        assert result["total_return"].tolist() == [0, 0]
        assert all(len(frame) == 200 for frame in event_runner.run_portfolios)
        return

    def forbidden(*_args: object, **_kwargs: object) -> None:
        pytest.fail("Unsupported routing must not construct or load a strategy")

    monkeypatch.setattr(strategy_class, "__init__", forbidden)
    monkeypatch.setattr(runner, "_get_price_snapshot", forbidden)
    grid = [{"custom_parameter": 1}, {"custom_parameter": 2}]
    result = runner.run_backtest(strategy_class, grid, execution_mode=mode)
    assert result.empty
    assert result.attrs["attempted"] == result.attrs["failed"] == 2
    assert result.attrs["succeeded"] == 0
    assert result.attrs["failures"] == runner.last_failures
    assert [item["params"] for item in runner.last_failures] == grid
    for failure in runner.last_failures:
        assert failure["error_type"] == error_type
        assert message in failure["error"]
    grid[0]["custom_parameter"] = 99
    assert result.attrs["failures"][0]["params"]["custom_parameter"] == 1


def test_omitted_mode_does_not_detect_event_callback(
    runner: Backtester,
) -> None:
    """Default mode stays vectorized and explicitly rejects an event class."""
    result = runner.run_backtest(HoldStrategy, [{}])
    assert result.attrs["failed"] == 1
    assert result.attrs["failures"][0]["error_type"] == "TypeError"
    assert "TradingStrategy" in result.attrs["failures"][0]["error"]


def test_snapshot_records_selected_modes_as_strings(
    runner: Backtester, tmp_path: Path
) -> None:
    """Preserve snapshot bytes while recording event failure for missing opens."""
    legacy = runner.run_backtest(SimpleMAStrategy, [{}])
    original = runner.save_data_snapshot(str(tmp_path))
    original_bytes = Path(original["data_path"]).read_bytes()
    event = runner.run_backtest(
        HoldStrategy, [{}], execution_mode=ExecutionMode.ON_BAR
    )
    exported = runner.save_data_snapshot(str(tmp_path))
    metadata = json.loads(
        Path(exported["metadata_path"]).read_text(encoding="utf-8")
    )
    assert Path(exported["data_path"]).read_bytes() == original_bytes
    assert exported["sha256"] == original["sha256"]
    assert event.attrs["data_sha256"] == legacy.attrs["data_sha256"]
    assert [run["execution_mode"] for run in metadata["runs"]] == [
        "vectorized",
        "on_bar",
    ]
    assert metadata["runs"][-1]["outcome"]["failed"] == 1
    recovered = runner.run_backtest(EMAStrategy, [{}])
    assert recovered.attrs["succeeded"] == 1
    assert recovered.attrs["failures"] == runner.last_failures == []
    assert event.attrs["failed"] == 1


@pytest.mark.parametrize(
    "field", ["stop_activation_policy", "stop_rebase_policy"]
)
@pytest.mark.parametrize(
    "value", ["after_fill", "keep_price", None, True, RebalancePolicy.EVERY_BAR]
)
def test_native_policy_options_require_enums(
    field: str, value: object, runner: Backtester
) -> None:
    """Reject invalid policies even before grid construction or data loading."""
    with pytest.raises(TypeError, match=field):
        EventConfig(**{field: value})
    with pytest.raises(TypeError, match=field):
        runner.run_backtest(HoldStrategy, [], **{field: value})


def test_native_policy_defaults_and_serializable_snapshot_isolation(
    tmp_path: Path,
) -> None:
    """Each grid keeps policy values and exact snapshot bytes independently."""
    config = EventConfig()
    assert config.stop_activation_policy is StopActivationPolicy.AFTER_FILL
    assert config.stop_rebase_policy is StopRebasePolicy.KEEP_PRICE
    prices = pd.DataFrame(
        {
            "date": pd.date_range("2026-01-01", periods=200),
            "open": 100.0,
            "high": 100.0,
            "low": 100.0,
            "close": 100.0,
        }
    )
    runner = Backtester(price_data=prices)
    first = runner.run_backtest(
        HoldStrategy,
        [{}, {}],
        execution_mode=ExecutionMode.ON_BAR,
        stop_activation_policy=StopActivationPolicy.NEXT_BAR,
        stop_rebase_policy=StopRebasePolicy.RECALCULATE_ON_ADDITION,
    )
    assert first.attrs["succeeded"] == 2
    portfolios = runner.run_portfolios
    journals = runner.run_journals
    for portfolio, journal in zip(portfolios, journals):
        assert portfolio.attrs["stop_activation_policy"] == "next_bar"
        assert (
            portfolio.attrs["stop_rebase_policy"] == "recalculate_on_addition"
        )
        assert (
            journal[0].config.stop_activation_policy
            is StopActivationPolicy.NEXT_BAR
        )
    exported = runner.save_data_snapshot(str(tmp_path))
    saved_bytes = Path(exported["data_path"]).read_bytes()
    second = runner.run_backtest(
        HoldStrategy, [{}], execution_mode=ExecutionMode.ON_BAR
    )
    assert second.attrs["succeeded"] == 1
    exported = runner.save_data_snapshot(str(tmp_path))
    assert Path(exported["data_path"]).read_bytes() == saved_bytes
    metadata = json.loads(
        Path(exported["metadata_path"]).read_text(encoding="utf-8")
    )
    assert [
        r["execution_settings"]["stop_activation_policy"]
        for r in metadata["runs"]
    ] == ["next_bar", "after_fill"]
    assert [
        r["execution_settings"]["stop_rebase_policy"] for r in metadata["runs"]
    ] == ["recalculate_on_addition", "keep_price"]
    assert portfolios[0].attrs["stop_activation_policy"] == "next_bar"
    assert first.attrs["data_sha256"] == second.attrs["data_sha256"]
