"""Native execution through public grids, snapshots and failure reporting."""

import hashlib
import json
from dataclasses import FrozenInstanceError
from pathlib import Path

import pandas as pd
import pytest
from test_event_execution import ScriptedStrategy
from test_native_stops import execute, ohlc

from backtester import Backtester
from data_models import DataMetadata
from event_execution import EventEngine
from event_strategy import (
    AbsoluteStop,
    CashTarget,
    EntryRelativeStop,
    EventConfig,
    ExecutionMode,
    RebalancePolicy,
    StopActivationPolicy,
    StopConflictPolicy,
    StopRebasePolicy,
    StrategyDecision,
)
from trading_ledger import RecordKind


@pytest.mark.parametrize("activation", list(StopActivationPolicy))
@pytest.mark.parametrize("rebase", list(StopRebasePolicy))
@pytest.mark.parametrize("conflict", list(StopConflictPolicy))
def test_public_native_policy_matrix_and_snapshot_isolation(
    activation: StopActivationPolicy,
    rebase: StopRebasePolicy,
    conflict: StopConflictPolicy,
    tmp_path: Path,
) -> None:
    """Real stops use both policies, one unchanged snapshot and isolated grids."""
    data = ohlc(
        [(100,) * 4, (100,) * 4, (120,) * 4, (120, 120, 95, 110)]
        + [(100,) * 4] * 196
    ).reset_index()
    runner = Backtester(
        price_data=data,
        initial_cash=10000,
        stake=0,
        commission=0,
        periods_per_year=52,
        metadata=DataMetadata(interval="1wk", source="synthetic"),
    )
    parameters = {
        "decisions": (
            StrategyDecision(CashTarget(1000), EntryRelativeStop(0.05)),
            StrategyDecision(CashTarget(2400)),
        )
    }
    result = runner.run_backtest(
        ScriptedStrategy,
        [parameters, parameters],
        execution_mode=ExecutionMode.ON_BAR,
        rebalance_policy=RebalancePolicy.ON_DECISION,
        stop_activation_policy=activation,
        stop_rebase_policy=rebase,
        stop_conflict_policy=conflict,
    )
    assert result.attrs["succeeded"] == 2
    assert result.attrs["failed"] == 0
    expected = (
        9890 if rebase is StopRebasePolicy.RECALCULATE_ON_ADDITION else 9700
    )
    # Nonzero returns are +2% and -310/10200 (or -500/10200), over 200 rows.
    annual_return = (
        -0.0027019607843137256 if expected == 9890 else -0.007545098039215686
    )
    assert result["annual_return"].tolist() == pytest.approx(
        [annual_return] * 2
    )
    portfolios, journals = runner.run_portfolios, runner.run_journals
    for portfolio, journal in zip(portfolios, journals):
        assert portfolio.iloc[-1].portfolio_value == expected
        assert portfolio.attrs["stop_activation_policy"] == activation.value
        assert portfolio.attrs["stop_rebase_policy"] == rebase.value
        assert portfolio.attrs["stop_conflict_policy"] == conflict.value
        assert portfolio.attrs["analysis_settings"]["periods_per_year"] == 52
        assert [(r.fill.quantity, r.fill.price) for r in journal if r.fill] == [
            (10, 100),
            (10, 120),
            (-20, 104.5 if expected == 9890 else 95),
        ]
    assert journals[0] == journals[1]
    assert journals[0][0].config == journals[1][0].config
    first_export = runner.save_data_snapshot(str(tmp_path))
    saved_bytes = Path(first_export["data_path"]).read_bytes()
    expected_hash = hashlib.sha256(saved_bytes).hexdigest()
    assert result.attrs["data_sha256"] == expected_hash
    fresh = runner.run_backtest(
        ScriptedStrategy,
        [parameters],
        execution_mode=ExecutionMode.ON_BAR,
        rebalance_policy=RebalancePolicy.ON_DECISION,
    )
    assert fresh.attrs["succeeded"] == 1
    assert runner.run_portfolios[0].iloc[-1].portfolio_value == 9700
    assert (
        runner.run_portfolios[0].attrs["stop_activation_policy"] == "after_fill"
    )
    assert runner.run_portfolios[0].attrs["stop_rebase_policy"] == "keep_price"
    second_export = runner.save_data_snapshot(str(tmp_path))
    assert Path(second_export["data_path"]).read_bytes() == saved_bytes
    assert fresh.attrs["data_sha256"] == expected_hash
    metadata = json.loads(Path(second_export["metadata_path"]).read_text())
    settings = [r["execution_settings"] for r in metadata["runs"]]
    assert [s["stop_activation_policy"] for s in settings] == [
        activation.value,
        "after_fill",
    ]
    assert [s["stop_rebase_policy"] for s in settings] == [
        rebase.value,
        "keep_price",
    ]
    assert [s["stop_conflict_policy"] for s in settings] == [
        conflict.value,
        "stop_first",
    ]
    assert portfolios[0].iloc[-1].portfolio_value == expected
    portfolios[0].iloc[0, portfolios[0].columns.get_loc("cash")] = -1
    assert runner.run_portfolios[0].iloc[0].cash == 10000


def test_entry_guard_failed_grid_retains_audit_and_snapshot(
    tmp_path: Path,
) -> None:
    """One rejected native entry fails its configuration before any fee."""
    data = ohlc([(100,) * 4] + [(90,) * 4] * 199).reset_index()
    runner = Backtester(
        price_data=data, initial_cash=10000, stake=0, commission=0.001
    )
    result = runner.run_backtest(
        ScriptedStrategy,
        [
            {
                "decisions": (
                    StrategyDecision(CashTarget(900), AbsoluteStop(stop)),
                )
            }
            for stop in (95, 80)
        ],
        execution_mode=ExecutionMode.ON_BAR,
    )
    assert result.attrs["failed"] == result.attrs["succeeded"] == 1
    assert result.attrs["run_indices"] == [1]
    assert runner.run_portfolios[0] is None
    assert runner.run_portfolios[1].iloc[-1].portfolio_value == 9999.1
    assert not any(r.fill for r in runner.run_journals[0])
    rejected = runner.run_journals[0][-1]
    assert rejected.kind is RecordKind.REJECTION
    assert rejected.after.fees == 0
    assert "already triggered" in result.attrs["failures"][0]["error"]
    assert result.attrs["failures"] == runner.last_failures
    assert runner.run_journals[1][-1].context_after.active_stop.price == 80
    exported = runner.save_data_snapshot(str(tmp_path))
    metadata = json.loads(Path(exported["metadata_path"]).read_text())
    assert metadata["runs"][0]["outcome"]["failed"] == 1
    assert metadata["runs"][0]["outcome"]["failures"] == [
        {
            "params": {
                "decisions": [
                    "StrategyDecision(target=CashTarget(amount=900.0), "
                    "stop=AbsoluteStop(price=95.0))"
                ]
            },
            "error_type": "ValueError",
            "error": "entry absolute stop already triggered",
        }
    ]


def test_future_changes_leave_past_native_states_and_journal_unchanged() -> (
    None
):
    """Future ranges cannot change initial fills or mutate captured snapshots."""
    decisions = (
        StrategyDecision(CashTarget(1000), EntryRelativeStop(0.05)),
        StrategyDecision(stop=AbsoluteStop(96)),
    )
    prefix = [(100,) * 4, (100,) * 4]
    _, first, states = execute(prefix + [(100, 101, 96, 100)], decisions)
    _, second, other_states = execute(prefix + [(90, 91, 89, 90)], decisions)
    assert states[:2] == other_states[:2]
    cutoff = pd.Timestamp("2024-01-03")
    assert [r for r in first if r.location.timestamp < cutoff] == [
        r for r in second if r.location.timestamp < cutoff
    ]
    old_stop = states[1][1].context.active_stop
    assert old_stop.price == 95
    with pytest.raises(FrozenInstanceError):
        old_stop.price = 1
    assert first[-1].context_after.active_stop is None
    assert second[-1].context_after.active_stop is None


def test_invalid_future_protected_bar_preserves_prefix_and_records_failure() -> (
    None
):
    """A malformed future range fails when consumed, after prior callbacks."""
    config = EventConfig(initial_capital=10000, transaction_cost_bps=0)
    strategy = ScriptedStrategy(
        config, (StrategyDecision(CashTarget(1000), AbsoluteStop(95)),)
    )
    engine = EventEngine(config)
    data = ohlc([(100,) * 4, (100,) * 4, (100, None, 95, 100)])
    with pytest.raises(ValueError, match="OHLC"):
        engine.run(strategy, data)
    assert len(strategy.observations) == 2
    assert strategy.observations[1][1].quantity == 10
    assert strategy.observations[1][1].context.active_stop.price == 95
    assert [r.fill.quantity for r in engine.journal if r.fill] == [10]
    assert engine.journal[-1].kind is RecordKind.REJECTION
    assert engine.journal[-1].location.timestamp == data.index[-1]
