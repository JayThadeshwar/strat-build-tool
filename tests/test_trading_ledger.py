"""Independent arithmetic for immutable state and averaged net fills."""

from dataclasses import FrozenInstanceError, fields, replace
from operator import setitem
from typing import get_type_hints

import pandas as pd
import pytest

from data_models import Instrument
from event_strategy import (
    CashTarget,
    EventConfig,
    EventDrivenStrategy,
    ExposureTarget,
    RebalancePolicy,
    StopConflictPolicy,
    StrategyDecision,
    TargetInstruction,
    TradingContext,
)
from trading_ledger import AuditLocation, ExecutionPhase, FillLedger, RecordKind


def test_callback_state_is_a_concrete_runtime_type() -> None:
    """Introspection needs no caller-provided stand-in after Task 2."""
    state_type = get_type_hints(EventDrivenStrategy.on_bar)["state"]
    assert state_type.__name__ == "TradingState"
    assert state_type.__dataclass_params__.frozen


def test_plan_average_entry_and_partial_sale() -> None:
    """3000 - 1000 - 1200 + 650 cash plus 15*130 holdings = 3400."""
    ledger = FillLedger(
        EventConfig(initial_capital=3000, transaction_cost_bps=0)
    )
    for quantity, price in [(10, 100), (10, 120), (-5, 130)]:
        ledger.fill(quantity, price, timestamp=pd.Timestamp("2026-01-02"))
    state = ledger.snapshot(pd.Timestamp("2026-01-02"), 130)
    assert state.cash == 1450
    assert state.quantity == 15
    assert state.average_entry == 110
    assert state.gross_realized_pnl == 100
    assert state.unrealized_pnl == 300
    assert state.marked_value == 1950
    assert state.equity == 3400
    assert state.actual_exposure == pytest.approx(1950 / 3400)
    assert state.fees == 0


@pytest.mark.parametrize(
    "side, reduce_price, close_price, cash, value",
    [(1, 130, 140, 1450, 1950), (-1, 90, 80, 4750, -1350)],
)
def test_long_and_short_add_reduce_and_flatten(
    side: int,
    reduce_price: float,
    close_price: float,
    cash: float,
    value: float,
) -> None:
    """Both sides realize 100 then 450; reducing retains the 110 entry basis."""
    ledger = FillLedger(
        EventConfig(initial_capital=3000, transaction_cost_bps=0)
    )
    timestamp = pd.Timestamp("2026-02-01")
    ledger.fill(side * 10, 100, timestamp=timestamp)
    added = ledger.fill(side * 10, 120, timestamp=timestamp)[0]
    assert added.after.average_entry == 110
    assert added.fill.portion == "increase"
    reduced = ledger.fill(-side * 5, reduce_price, timestamp=timestamp)[0]
    state = ledger.snapshot(timestamp, reduce_price)
    assert reduced.fill.portion == "reduce"
    assert state.cash == cash
    assert state.marked_value == value
    assert state.quantity == side * 15
    assert state.average_entry == 110
    assert state.gross_realized_pnl == 100
    assert state.unrealized_pnl == 300
    assert state.equity == 3400
    closed = ledger.fill(-side * 15, close_price, timestamp=timestamp)[0]
    final = ledger.snapshot(timestamp, close_price)
    assert closed.fill.portion == "close"
    assert final.average_entry is None
    assert final.quantity == final.marked_value == final.actual_exposure == 0
    assert final.unrealized_pnl == final.fees == 0
    assert final.cash == final.equity == 3550
    assert final.gross_realized_pnl == 550


@pytest.mark.parametrize(
    "side, reversal_price, mark, expected_cash, expected_fees, final_cash",
    [
        (1, 120, 110, 1229.27, 0.73, 1064.105),
        (-1, 80, 90, 929.43, 0.57, 1064.295),
    ],
)
def test_fractional_reversals_charge_each_portion_once(
    side: int,
    reversal_price: float,
    mark: float,
    expected_cash: float,
    expected_fees: float,
    final_cash: float,
) -> None:
    """2.5 units close for 50 gross profit, and 1.5 open on the opposite side."""
    ledger = FillLedger(
        EventConfig(initial_capital=1000, transaction_cost_bps=10)
    )
    timestamp = pd.Timestamp("2026-01-01 12:00:00.000000123", tz="UTC")
    opening = ledger.fill(side * 2.5, 100, timestamp=timestamp)[0]
    before_reversal = ledger.snapshot(timestamp, 100)
    closing, opening_other_side = ledger.fill(
        -side * 4, reversal_price, timestamp=timestamp
    )
    state = ledger.snapshot(timestamp, mark)
    assert opening.fill.fee == 0.25
    assert before_reversal.cash == (749.75 if side == 1 else 1249.75)
    assert before_reversal.equity == 999.75
    assert state.quantity == -side * 1.5
    assert state.average_entry == reversal_price
    assert state.gross_realized_pnl == 50
    assert state.unrealized_pnl == 15
    assert state.cash == pytest.approx(expected_cash)
    assert state.fees == pytest.approx(expected_fees)
    assert state.equity == pytest.approx(1065 - expected_fees)
    assert state.equity == pytest.approx(state.cash + state.marked_value)
    assert closing.after.quantity == 0
    assert closing.after.average_entry is None
    assert closing.after.gross_realized_pnl == 50
    assert closing.after == opening_other_side.before
    assert closing.fill.fill_id == opening_other_side.fill.fill_id == 2
    assert closing.record_id == 2
    assert opening_other_side.record_id == 3
    assert closing.fill.quantity == -side * 2.5
    assert opening_other_side.fill.quantity == -side * 1.5
    assert closing.fill.fee == pytest.approx(0.3 if side == 1 else 0.2)
    assert opening_other_side.fill.fee == pytest.approx(
        0.18 if side == 1 else 0.12
    )
    assert closing.fill.portion == "close"
    assert opening_other_side.fill.portion == "open"
    assert closing.location.timestamp == timestamp
    assert closing.location == opening_other_side.location
    ledger.fill(side * 1.5, mark, timestamp=timestamp)
    final = ledger.snapshot(timestamp, mark)
    assert final.cash == final.equity == pytest.approx(final_cash)
    assert final.gross_realized_pnl == 65
    assert final.average_entry is None
    assert final.unrealized_pnl == 0
    assert final.fees == pytest.approx(0.895 if side == 1 else 0.705)
    # Neither the opening snapshot nor its journal balance acquires later P&L.
    assert (
        opening.after.gross_realized_pnl
        == before_reversal.gross_realized_pnl
        == 0
    )
    assert opening.after.quantity == before_reversal.quantity == side * 2.5


@pytest.mark.parametrize("quantity", [0, -0.0])
def test_noop_is_exact_and_has_no_cost_or_record(quantity: float) -> None:
    """A zero delta is not turnover, even when fees are configured."""
    ledger = FillLedger(
        EventConfig(initial_capital=1000, transaction_cost_bps=10)
    )
    timestamp = pd.Timestamp("2026-01-01")
    ledger.fill(0.5, 100, timestamp=timestamp)
    original = ledger.snapshot(timestamp, 100)
    journal = ledger.journal
    assert ledger.fill(quantity, 100, timestamp=timestamp) == ()
    assert ledger.snapshot(timestamp, 100) == original
    assert ledger.journal == journal
    assert (
        ledger.fill(1e-10, 100, timestamp=timestamp)[0].fill.quantity == 1e-10
    )
    assert len(ledger.journal) == 2


@pytest.mark.parametrize("field", ["quantity", "price"])
@pytest.mark.parametrize(
    "invalid", [True, False, None, "1", [], {}, 1j, float("nan"), float("inf")]
)
def test_invalid_fill_scalars_leave_account_and_journal_unchanged(
    field: str, invalid: object
) -> None:
    """A failed delta/price validation cannot spend cash, fees or sequence IDs."""
    ledger = FillLedger(EventConfig(initial_capital=1000))
    timestamp = pd.Timestamp("2026-01-01")
    original = ledger.snapshot(timestamp, 100)
    inputs = {
        "quantity": 1,
        "price": 100,
        "timestamp": timestamp,
        field: invalid,
    }
    with pytest.raises(ValueError):
        ledger.fill(**inputs)
    assert ledger.snapshot(timestamp, 100) == original
    assert ledger.journal == ()
    assert ledger.fill(1, 100, timestamp=timestamp)[0].record_id == 1


@pytest.mark.parametrize("price", [0, -1, 1e308])
def test_invalid_price_or_overflow_is_atomic(price: float) -> None:
    """Reject nonpositive prices and economic overflow without partial fills."""
    ledger = FillLedger(EventConfig(initial_capital=1000))
    timestamp = pd.Timestamp("2026-01-01")
    with pytest.raises(ValueError):
        ledger.fill(10, price, timestamp=timestamp)
    assert ledger.journal == ()
    assert ledger.snapshot(timestamp, 100).cash == 1000


def test_zero_equity_flat_state_and_invalid_marks() -> None:
    """A closed bankrupt account is finite; nonflat zero/negative marks fail."""
    ledger = FillLedger(
        EventConfig(initial_capital=100, transaction_cost_bps=0)
    )
    timestamp = pd.Timestamp("2026-01-01")
    ledger.fill(-1, 100, timestamp=timestamp)
    for price in (200, 201, float("inf"), 0, -1):
        with pytest.raises(ValueError):
            ledger.snapshot(timestamp, price)
    ledger.fill(1, 200, timestamp=timestamp)
    state = ledger.snapshot(timestamp, 200)
    assert state.cash == state.equity == state.quantity == 0
    assert state.actual_exposure == 0
    assert state.gross_realized_pnl == -100
    assert state.average_entry is None
    old_journal = ledger.journal
    with pytest.raises(ValueError, match="positive equity"):
        ledger.fill(1, 100, timestamp=timestamp)
    assert ledger.journal == old_journal


def test_reversal_rejection_does_not_leave_a_partial_close() -> None:
    """Reject the whole reversal if total fees exhaust equity after its close."""
    ledger = FillLedger(
        EventConfig(initial_capital=1000, transaction_cost_bps=1000)
    )
    timestamp = pd.Timestamp("2026-01-01")
    ledger.fill(1, 100, timestamp=timestamp)
    before = ledger.snapshot(timestamp, 100)
    journal = ledger.journal
    with pytest.raises(ValueError, match="equity"):
        ledger.fill(-200, 100, timestamp=timestamp)
    assert ledger.journal == journal
    assert ledger.snapshot(timestamp, 100) == before


@pytest.mark.parametrize("scale", [1, 1e-12])
@pytest.mark.parametrize("surplus", [-1e-10, 0, 1e-10])
def test_close_settlement_cancellation_boundary(
    scale: float, surplus: float
) -> None:
    """Flatten at zero within roundoff, retain surplus, reject real deficits."""
    ledger = FillLedger(
        EventConfig(
            initial_capital=(515 + surplus) * scale,
            transaction_cost_bps=100,
        )
    )
    timestamp = pd.Timestamp("2024-01-03")
    quantity = 500 * scale / 7.77
    ledger.fill(-quantity, 7.77, timestamp=timestamp)
    before = ledger.snapshot(timestamp, 15.54)
    journal = ledger.journal
    if surplus < 0:
        with pytest.raises(ValueError, match="nonnegative"):
            ledger.fill(quantity, 15.54, timestamp=timestamp)
        assert ledger.journal == journal
        assert ledger.snapshot(timestamp, 15.54) == before
        return
    closed = ledger.fill(quantity, 15.54, timestamp=timestamp)[0]
    state = ledger.snapshot(timestamp, 15.54)
    assert state.cash == state.equity == closed.after.cash
    if surplus == 0:
        assert state.cash == 0
    else:
        assert state.cash == pytest.approx(surplus * scale, rel=0.003, abs=0)
    assert state.quantity == state.actual_exposure == 0
    assert state.average_entry is None
    assert state.gross_realized_pnl == pytest.approx(
        -500 * scale, rel=1e-14, abs=0
    )
    assert state.fees == pytest.approx(15 * scale, rel=1e-14, abs=0)
    assert closed.fill.fee == pytest.approx(10 * scale, rel=1e-14, abs=0)
    assert closed.fill.quantity == quantity
    assert closed.before == journal[0].after


def test_audit_decisions_targets_actions_and_unfilled_links() -> None:
    """Persistent rebalances and final/cancelled instructions retain causality."""
    timestamp = pd.Timestamp("2026-02-01")
    ledger = FillLedger(
        EventConfig(initial_capital=1000, transaction_cost_bps=0)
    )
    decision = ledger.record(
        RecordKind.DECISION,
        AuditLocation(timestamp, ExecutionPhase.CLOSE, "strategy decision"),
        decision=StrategyDecision(ExposureTarget(0.5)),
    )
    pending = TradingContext(
        pending_target=TargetInstruction(
            decision.record_id, ExposureTarget(0.5)
        )
    )
    queued = ledger.record(
        RecordKind.ACTION,
        AuditLocation(
            timestamp, ExecutionPhase.CLOSE, "queued", decision.record_id
        ),
        context=pending,
    )
    active = TradingContext(active_target=pending.pending_target)
    activated = ledger.record(
        RecordKind.ACTION,
        AuditLocation(
            timestamp, ExecutionPhase.OPENING, "activated", decision.record_id
        ),
        context=active,
    )
    filled = ledger.fill(5, 100, timestamp=timestamp)[0]
    assert [item.record_id for item in ledger.journal] == [1, 2, 3, 4]
    assert filled.location.parent_id == decision.record_id
    assert filled.location.phase is ExecutionPhase.OPENING
    assert filled.location.reason == "target rebalance"
    assert queued.context_before == TradingContext()
    assert queued.context_after == activated.context_before == pending
    assert activated.context_after == filled.context_before == active
    assert queued.before == queued.after == activated.before == activated.after
    second = ledger.record(
        RecordKind.DECISION,
        AuditLocation(timestamp, ExecutionPhase.CLOSE, "repeat decision"),
        decision=StrategyDecision(ExposureTarget(0.5)),
    )
    assert second.record_id != decision.record_id
    for kind, phase in (
        (RecordKind.CANCELLATION, ExecutionPhase.OPENING),
        (RecordKind.REJECTION, ExecutionPhase.OPENING),
        (RecordKind.UNFILLED, ExecutionPhase.FINAL),
    ):
        outcome = ledger.record(
            kind,
            AuditLocation(timestamp, phase, kind.value, second.record_id),
            context=TradingContext(),
        )
        assert outcome.kind is kind
        assert outcome.before == outcome.after
        assert outcome.fill is None
        assert outcome.location.parent_id == second.record_id
    assert ledger.snapshot(timestamp, 100).context == TradingContext()
    assert len(ledger.journal) == 8


def test_reversal_portions_reference_the_active_decision() -> None:
    """Both halves preserve the active target ID as well as their shared fill ID."""
    timestamp = pd.Timestamp("2026-01-01")
    ledger = FillLedger(
        EventConfig(initial_capital=1000, transaction_cost_bps=0)
    )
    ledger.fill(2, 100, timestamp=timestamp)
    decision = ledger.record(
        RecordKind.DECISION,
        AuditLocation(timestamp, ExecutionPhase.CLOSE, "reverse"),
        decision=StrategyDecision(CashTarget(-100)),
    )
    ledger.record(
        RecordKind.ACTION,
        AuditLocation(
            timestamp, ExecutionPhase.OPENING, "activate", decision.record_id
        ),
        context=TradingContext(
            active_target=TargetInstruction(2, CashTarget(-100))
        ),
    )
    closing, opening = ledger.fill(-3, 100, timestamp=timestamp)
    assert closing.location.parent_id == opening.location.parent_id == 2
    assert closing.fill.fill_id == opening.fill.fill_id == 4
    assert closing.record_id == 4
    assert opening.record_id == 5


def test_snapshots_records_and_nested_context_are_immutable_and_isolated() -> (
    None
):
    """Retaining old state/records cannot expose later fills or caller list edits."""
    timestamp = pd.Timestamp("2026-01-01")
    config = EventConfig(
        initial_capital=1000,
        transaction_cost_bps=0,
        rebalance_policy=RebalancePolicy.ON_DECISION,
        stop_conflict_policy=StopConflictPolicy.TARGET_FIRST,
    )
    instrument = Instrument("TEST", "USD")
    ledger = FillLedger(config, instrument)
    ids = ["internal-protection-1"]
    context = TradingContext(protection_ids=ids)
    decision = ledger.record(
        RecordKind.DECISION,
        AuditLocation(timestamp, ExecutionPhase.CLOSE, "decision"),
        decision=StrategyDecision(CashTarget(500)),
    )
    context = replace(
        context, active_target=TargetInstruction(1, CashTarget(500))
    )
    ledger.record(
        RecordKind.ACTION,
        AuditLocation(timestamp, ExecutionPhase.OPENING, "context", 1),
        context=context,
    )
    record = ledger.fill(5, 100, timestamp=timestamp)[0]
    state = ledger.snapshot(timestamp, 100)
    old_journal = ledger.journal
    ids.append("later")
    assert state.context.protection_ids == ("internal-protection-1",)
    assert state.rebalance_policy is RebalancePolicy.ON_DECISION
    assert state.stop_conflict_policy is StopConflictPolicy.TARGET_FIRST
    assert record.config == config
    assert record.config.rebalance_policy is RebalancePolicy.ON_DECISION
    assert record.config.stop_conflict_policy is StopConflictPolicy.TARGET_FIRST
    for frozen in (
        state,
        state.instrument,
        state.context,
        state.context.active_target,
        state.context.active_target.target,
        record,
        record.fill,
        record.before,
        record.after,
        record.location,
        record.config,
        decision.decision,
        decision.decision.target,
    ):
        for field in fields(frozen):
            with pytest.raises(FrozenInstanceError):
                setattr(frozen, field.name, None)
    with pytest.raises(TypeError):
        setitem(old_journal, 0, record)
    ledger.fill(-5, 120, timestamp=timestamp)
    assert state.cash == 500
    assert state.quantity == record.after.quantity == 5
    assert state.gross_realized_pnl == record.after.gross_realized_pnl == 0
    assert len(old_journal) == 3
    assert len(ledger.journal) == 4
    assert FillLedger(config, instrument).snapshot(timestamp, 100).cash == 1000


def test_identical_independent_ledgers_have_identical_records() -> None:
    """Sequence IDs and economics do not depend on wall clock or another run."""
    config = EventConfig(initial_capital=1000, transaction_cost_bps=10)
    first, second = FillLedger(config), FillLedger(config)
    timestamp = pd.Timestamp("2026-01-01")
    for ledger in (first, second):
        for quantity, price in [(1.5, 100), (-2.5, 120), (0.5, 110)]:
            ledger.fill(quantity, price, timestamp=timestamp)
    assert first.journal == second.journal
    assert first.snapshot(timestamp, 110) == second.snapshot(timestamp, 110)
    first.fill(0.5, 110, timestamp=timestamp)
    assert len(first.journal) == 5
    assert len(second.journal) == 4


def test_snapshot_does_not_export_the_journal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Snapshots remain bounded account/context values as journal history grows."""
    ledger = FillLedger(
        EventConfig(initial_capital=1000, transaction_cost_bps=0)
    )
    timestamp = pd.Timestamp("2026-01-01")
    for _ in range(20):
        ledger.fill(1, 100, timestamp=timestamp)
        ledger.fill(-1, 100, timestamp=timestamp)

    def forbidden_export(_ledger: FillLedger) -> None:
        pytest.fail(
            "Snapshots must not export/copy accumulated journal history"
        )

    monkeypatch.setattr(FillLedger, "journal", property(forbidden_export))
    state = ledger.snapshot(timestamp, 100)
    assert state.equity == 1000
    assert not hasattr(state, "journal")
    assert not hasattr(state, "completed_trades")
    assert not hasattr(state, "history")


@pytest.mark.parametrize("parent", [0, -1, 1, 1.5, True, [], "1"])
def test_invalid_parent_links_are_atomic(parent: object) -> None:
    """IDs must reference a preceding local record, without coercion."""
    ledger = FillLedger(EventConfig())
    with pytest.raises(ValueError):
        ledger.fill(
            1, 100, timestamp=pd.Timestamp("2026-01-01"), parent_id=parent
        )
    assert ledger.journal == ()


@pytest.mark.parametrize("timestamp", [None, pd.NaT, "2026-01-01", []])
def test_invalid_bar_labels_are_atomic(timestamp: object) -> None:
    """No fill may fabricate a timestamp or retain a mutable label."""
    ledger = FillLedger(EventConfig())
    with pytest.raises(ValueError, match="timestamp"):
        ledger.fill(1, 100, timestamp=timestamp)
    with pytest.raises(ValueError, match="timestamp"):
        ledger.snapshot(timestamp, 100)
    assert ledger.journal == ()


def test_invalid_context_and_action_payloads_are_rejected() -> None:
    """Reject mutable nested inputs, missing decisions, and forged target links."""
    ledger = FillLedger(EventConfig())
    location = AuditLocation(
        pd.Timestamp("2026-01-01"), ExecutionPhase.CLOSE, "test"
    )
    with pytest.raises(TypeError):
        TradingContext(active_target={"amount": 500})
    with pytest.raises(TypeError):
        TradingContext(protection_ids=[["nested"]])
    with pytest.raises(TypeError):
        TradingContext(protection_ids="not-a-sequence-of-IDs")
    for invalid in (0, -1, True, "1", []):
        with pytest.raises(ValueError):
            TargetInstruction(invalid, CashTarget(500))
    with pytest.raises(TypeError):
        TargetInstruction(1, {"amount": 500})
    with pytest.raises(ValueError):
        ledger.record(RecordKind.FILL, location)
    with pytest.raises(TypeError):
        ledger.record(RecordKind.DECISION, location)
    with pytest.raises(ValueError):
        ledger.record(
            RecordKind.ACTION,
            location,
            decision=StrategyDecision(CashTarget(1)),
        )
    with pytest.raises(TypeError):
        ledger.record(RecordKind.ACTION, location, context={})
    with pytest.raises(ValueError):
        ledger.record(
            RecordKind.ACTION,
            location,
            context=TradingContext(
                active_target=TargetInstruction(1, CashTarget(500))
            ),
        )
    assert ledger.journal == ()
    ledger.record(
        RecordKind.DECISION,
        location,
        decision=StrategyDecision(CashTarget(500)),
    )
    with pytest.raises(ValueError, match="match"):
        ledger.record(
            RecordKind.ACTION,
            location,
            context=TradingContext(
                active_target=TargetInstruction(1, CashTarget(600))
            ),
        )
    ledger.record(RecordKind.ACTION, location)
    with pytest.raises(ValueError, match="match"):
        ledger.record(
            RecordKind.ACTION,
            location,
            context=TradingContext(
                pending_target=TargetInstruction(2, CashTarget(500))
            ),
        )
    assert len(ledger.journal) == 2


@pytest.mark.parametrize(
    "side, first_price, exit_price, entry, cash, fees",
    [(1, 80, 120, 95, 2198.9, 1.1), (-1, 120, 80, 105, 3948.85, 1.15)],
)
def test_unequal_fractional_additions_weight_basis_and_keep_fees_separate(
    side: int,
    first_price: float,
    exit_price: float,
    entry: float,
    cash: float,
    fees: float,
) -> None:
    """2.5:7.5 weighting gives 95/105; 1.25 units realize 31.25 gross."""
    ledger = FillLedger(
        EventConfig(initial_capital=3000, transaction_cost_bps=10)
    )
    timestamp = pd.Timestamp("2026-01-01")
    ledger.fill(side * 2.5, first_price, timestamp=timestamp)
    ledger.fill(side * 7.5, 100, timestamp=timestamp)
    ledger.fill(-side * 1.25, exit_price, timestamp=timestamp)
    state = ledger.snapshot(timestamp, exit_price)
    assert state.average_entry == entry
    assert state.quantity == side * 8.75
    assert state.cash == pytest.approx(cash)
    assert state.fees == pytest.approx(fees)
    assert state.gross_realized_pnl == 31.25
    assert state.unrealized_pnl == 218.75
    assert state.equity == pytest.approx(3250 - fees)
    assert state.equity == pytest.approx(cash + side * 8.75 * exit_price)
    assert state.actual_exposure == pytest.approx(
        side * 8.75 * exit_price / (3250 - fees)
    )
