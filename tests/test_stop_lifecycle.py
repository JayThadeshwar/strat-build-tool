"""Independent stop contract and lifecycle examples, without native triggers."""

from dataclasses import FrozenInstanceError, replace
from typing import Tuple, Type, Union

import pandas as pd
import pytest

from event_strategy import (
    AbsoluteStop,
    CancelStop,
    CashTarget,
    EntryRelativeStop,
    EventConfig,
    ExposureTarget,
    StopActivationPolicy,
    StopRebasePolicy,
    StopSnapshot,
    StopStatus,
    StrategyDecision,
    TargetInstruction,
    TradingContext,
    TradingState,
)
from stop_lifecycle import StopLifecycle
from trading_ledger import AuditLocation, ExecutionPhase, FillLedger, RecordKind

DATES = pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-05", "2026-01-06"])


def setup_lifecycle(
    **settings: Union[StopActivationPolicy, StopRebasePolicy],
) -> Tuple[FillLedger, StopLifecycle]:
    """One isolated ledger owns both economics and protection audit."""
    ledger = FillLedger(
        EventConfig(initial_capital=10000, transaction_cost_bps=0, **settings)
    )
    return ledger, StopLifecycle(ledger)


def submit(
    ledger: FillLedger,
    lifecycle: StopLifecycle,
    decision: StrategyDecision,
    day: int = 0,
    price: float = 100,
) -> int:
    """Record real decisions before asking the lifecycle to consume them."""
    record = ledger.record(
        RecordKind.DECISION,
        AuditLocation(DATES[day], ExecutionPhase.CLOSE, "test decision"),
        decision=decision,
    )
    lifecycle.submit(
        ledger.snapshot(DATES[day], price), record.record_id, close_price=price
    )
    return record.record_id


def fill(
    ledger: FillLedger,
    lifecycle: StopLifecycle,
    quantity: float,
    price: float,
    day: int = 1,
) -> TradingState:
    """Use actual ledger fills, keeping expected prices independent."""
    records = ledger.fill(quantity, price, timestamp=DATES[day])
    lifecycle.after_fill(records)
    return ledger.snapshot(DATES[day], price)


@pytest.mark.parametrize("stop_type", [AbsoluteStop, EntryRelativeStop])
@pytest.mark.parametrize(
    "value",
    [True, False, float("nan"), float("inf"), "0.05", None, [0.05], -1, 0],
)
def test_stop_scalar_validation(
    stop_type: Union[Type[AbsoluteStop], Type[EntryRelativeStop]], value: object
) -> None:
    """Prices/distances reject invalid types, nonfinite and nonpositive values."""
    with pytest.raises(ValueError):
        stop_type(value)


@pytest.mark.parametrize("distance", [1, 1.01])
def test_distance_is_strictly_less_than_one(distance: float) -> None:
    """Long relative stops must retain a positive price."""
    with pytest.raises(ValueError):
        EntryRelativeStop(distance)


@pytest.mark.parametrize("target", [CashTarget(0), ExposureTarget(0)])
@pytest.mark.parametrize("stop", [AbsoluteStop(95), EntryRelativeStop(0.05)])
def test_zero_target_with_new_protection_is_contradictory(
    target: Union[CashTarget, ExposureTarget],
    stop: Union[AbsoluteStop, EntryRelativeStop],
) -> None:
    """Reject conflicting instructions instead of silently dropping protection."""
    with pytest.raises(ValueError, match="zero target"):
        StrategyDecision(target, stop)
    assert StrategyDecision(target, CancelStop()).target == target


def test_decision_commands_and_snapshots_are_immutable() -> None:
    """Stop-only is explicit; empty instructions and untyped stops reject."""
    command = EntryRelativeStop(0.05)
    assert StrategyDecision(stop=command).target is None
    with pytest.raises(TypeError, match="target or stop"):
        StrategyDecision()
    with pytest.raises(TypeError, match="stop"):
        StrategyDecision(stop=95)
    with pytest.raises(FrozenInstanceError):
        command.distance = 0.1
    assert TradingContext(None, None, ["legacy"]).protection_ids == ("legacy",)


@pytest.mark.parametrize(
    "side, price, expected", [(1, 105, 99.75), (-1, 100, 105)]
)
def test_entry_uses_actual_fill_and_retains_old_snapshots(
    side: int, price: float, expected: float
) -> None:
    """Initial basis comes from the next opening fill, never submission close."""
    ledger, lifecycle = setup_lifecycle()
    decision_id = submit(
        ledger,
        lifecycle,
        StrategyDecision(CashTarget(side * 1000), EntryRelativeStop(0.05)),
    )
    pending = ledger.snapshot(DATES[0], 100)
    assert pending.context.pending_stop.price is None
    assert pending.context.pending_stop.status is StopStatus.SUBMITTED
    lifecycle.at_open(ledger.snapshot(DATES[1], price))
    active = fill(ledger, lifecycle, side * 10, price)
    stop = active.context.active_stop
    assert stop.price == expected
    assert stop.side == side
    assert stop.decision_id == decision_id
    assert stop.activation_phase is ExecutionPhase.OPENING
    assert active.context.pending_stop is None
    assert pending.context.active_stop is None
    assert pending.context.pending_stop.price is None
    with pytest.raises(FrozenInstanceError):
        stop.price = 1
    assert [
        r.location.reason for r in ledger.journal if r.kind is RecordKind.ACTION
    ] == ["stop created", "stop activated"]
    assert ledger.journal[-1].location.parent_id == decision_id


def test_next_bar_waits_for_following_available_open() -> None:
    """A weekend is not a guessed next timestamp; repeated entry-bar calls wait."""
    ledger, lifecycle = setup_lifecycle(
        stop_activation_policy=StopActivationPolicy.NEXT_BAR
    )
    submit(
        ledger,
        lifecycle,
        StrategyDecision(CashTarget(1000), EntryRelativeStop(0.05)),
    )
    state = fill(ledger, lifecycle, 10, 100)
    scheduled = state.context.scheduled_stop
    assert scheduled.price == 95
    assert scheduled.activation_after == DATES[1]
    assert state.context.active_stop is None
    lifecycle.at_open(state)
    assert ledger.snapshot(DATES[1], 100).context.active_stop is None
    lifecycle.at_open(ledger.snapshot(DATES[2], 90))
    activated = ledger.snapshot(DATES[2], 90).context.active_stop
    assert activated.stop_id == scheduled.stop_id
    assert activated.price == 95
    assert state.context.scheduled_stop == scheduled
    assert [
        r.location.reason for r in ledger.journal if r.kind is RecordKind.ACTION
    ] == ["stop created", "stop scheduled", "stop activated"]


@pytest.mark.parametrize(
    "policy, expected",
    [
        (StopRebasePolicy.KEEP_PRICE, 95),
        (StopRebasePolicy.RECALCULATE_ON_ADDITION, 104.5),
    ],
)
@pytest.mark.parametrize("activation", list(StopActivationPolicy))
def test_weighted_average_addition_and_partial_reduction(
    policy: StopRebasePolicy, expected: float, activation: StopActivationPolicy
) -> None:
    """10@100 + 10@120 averages 110; a partial reduction never reprices."""
    ledger, lifecycle = setup_lifecycle(
        stop_rebase_policy=policy, stop_activation_policy=activation
    )
    submit(
        ledger,
        lifecycle,
        StrategyDecision(CashTarget(1000), EntryRelativeStop(0.05)),
    )
    original = fill(ledger, lifecycle, 10, 100)
    added = fill(ledger, lifecycle, 10, 120)
    stop = added.context.active_stop or added.context.scheduled_stop
    assert added.quantity == 20
    assert added.average_entry == 110
    assert stop.price == expected
    assert (
        original.context.active_stop or original.context.scheduled_stop
    ).price == 95
    reduced = fill(ledger, lifecycle, -10, 130)
    assert reduced.quantity == 10
    assert (
        reduced.context.active_stop or reduced.context.scheduled_stop
    ).price == expected
    before_noop = ledger.journal
    fill(ledger, lifecycle, 0, 140)
    assert ledger.journal == before_noop
    rebases = [r for r in ledger.journal if r.location.reason == "stop rebased"]
    assert len(rebases) == (
        1 if policy is StopRebasePolicy.RECALCULATE_ON_ADDITION else 0
    )
    if rebases:
        assert (
            ledger.journal[rebases[0].location.parent_id - 1].fill.price == 120
        )
    if activation is StopActivationPolicy.NEXT_BAR:
        assert added.context.active_stop is None
        assert stop.activation_after == DATES[1]


@pytest.mark.parametrize("policy", list(StopRebasePolicy))
def test_absolute_stop_never_rebases(policy: StopRebasePolicy) -> None:
    """Absolute 95 remains 95 even though the weighted average becomes 110."""
    ledger, lifecycle = setup_lifecycle(stop_rebase_policy=policy)
    submit(
        ledger, lifecycle, StrategyDecision(CashTarget(1000), AbsoluteStop(95))
    )
    fill(ledger, lifecycle, 10, 100)
    assert fill(ledger, lifecycle, 10, 120).context.active_stop.price == 95
    assert not any(r.location.reason == "stop rebased" for r in ledger.journal)


@pytest.mark.parametrize("activation", list(StopActivationPolicy))
@pytest.mark.parametrize("delta", [-10, -20])
def test_close_or_reversal_invalidates_old_protection(
    activation: StopActivationPolicy, delta: float
) -> None:
    """Neither active nor delayed long protection can attach to a short."""
    ledger, lifecycle = setup_lifecycle(stop_activation_policy=activation)
    submit(
        ledger, lifecycle, StrategyDecision(CashTarget(1000), AbsoluteStop(95))
    )
    fill(ledger, lifecycle, 10, 100)
    after = fill(ledger, lifecycle, delta, 100, day=2)
    assert after.context.active_stop is after.context.scheduled_stop is None
    assert ledger.journal[-1].kind is RecordKind.CANCELLATION


@pytest.mark.parametrize("activation", list(StopActivationPolicy))
def test_replacement_gap_is_atomic_at_next_open_without_extra_delay(
    activation: StopActivationPolicy,
) -> None:
    """A valid replacement at close100 activates at open92, retaining price95."""
    ledger, lifecycle = setup_lifecycle(stop_activation_policy=activation)
    ledger.fill(20, 100, timestamp=DATES[0])
    submit(ledger, lifecycle, StrategyDecision(stop=AbsoluteStop(90)))
    lifecycle.at_open(ledger.snapshot(DATES[1], 100))
    original = ledger.snapshot(DATES[1], 100)
    submit(ledger, lifecycle, StrategyDecision(stop=AbsoluteStop(95)), day=1)
    pending = ledger.snapshot(DATES[1], 100)
    assert pending.context.active_stop.price == 90
    lifecycle.at_open(pending)
    assert ledger.snapshot(DATES[1], 100).context.active_stop.price == 90
    lifecycle.at_open(ledger.snapshot(DATES[2], 92))
    new = ledger.snapshot(DATES[2], 92)
    assert new.context.active_stop.price == 95
    assert new.context.scheduled_stop is None
    assert (
        new.context.active_stop.stop_id != original.context.active_stop.stop_id
    )
    assert new.quantity == original.quantity == 20
    assert new.context.pending_target is None
    replacement = next(
        r for r in ledger.journal if r.location.reason == "stop replaced"
    )
    assert replacement.context_before.active_stop.price == 90
    assert replacement.context_after.active_stop.price == 95


def test_relative_replacement_uses_current_average_not_close() -> None:
    """Replacement uses average110, not close130; resolves to104.5."""
    ledger, lifecycle = setup_lifecycle()
    ledger.fill(10, 100, timestamp=DATES[0])
    ledger.fill(10, 120, timestamp=DATES[0])
    submit(
        ledger,
        lifecycle,
        StrategyDecision(stop=EntryRelativeStop(0.05)),
        price=130,
    )
    lifecycle.at_open(ledger.snapshot(DATES[1], 120))
    assert ledger.snapshot(DATES[1], 120).context.active_stop.price == 104.5


@pytest.mark.parametrize(
    "side, stop, close",
    [
        (1, AbsoluteStop(101), 100),
        (-1, AbsoluteStop(99), 100),
        (1, EntryRelativeStop(0.05), 90),
        (-1, EntryRelativeStop(0.05), 110),
    ],
)
def test_invalid_replacement_rejects_at_submission(
    side: int, stop: Union[AbsoluteStop, EntryRelativeStop], close: float
) -> None:
    """Only known completed-close information validates replacement direction."""
    ledger, lifecycle = setup_lifecycle()
    ledger.fill(side * 10, 100, timestamp=DATES[0])
    with pytest.raises(ValueError, match="replacement"):
        submit(ledger, lifecycle, StrategyDecision(stop=stop), price=close)
    assert ledger.journal[-1].kind is RecordKind.REJECTION
    assert ledger.snapshot(DATES[0], close).context.pending_stop is None


def test_cancel_is_delayed_and_absent_cancel_is_audited() -> None:
    """Cancellation retains old snapshots and never trades or resubmits targets."""
    ledger, lifecycle = setup_lifecycle()
    submit(
        ledger, lifecycle, StrategyDecision(CashTarget(1000), AbsoluteStop(95))
    )
    old = fill(ledger, lifecycle, 10, 100)
    submit(ledger, lifecycle, StrategyDecision(stop=CancelStop()), day=1)
    assert (
        ledger.snapshot(DATES[1], 100).context.active_stop
        == old.context.active_stop
    )
    lifecycle.at_open(ledger.snapshot(DATES[2], 100))
    assert ledger.snapshot(DATES[2], 100).context.active_stop is None
    assert old.context.active_stop.price == 95
    submit(ledger, lifecycle, StrategyDecision(stop=CancelStop()), day=2)
    lifecycle.at_open(ledger.snapshot(DATES[3], 100))
    assert ledger.journal[-1].kind is RecordKind.CANCELLATION
    assert "absent" in ledger.journal[-1].location.reason
    assert len([r for r in ledger.journal if r.fill]) == 1


def test_flat_stop_only_creation_rejects_and_audits() -> None:
    """A stop needs either current holdings or an explicit new-entry target."""
    ledger, lifecycle = setup_lifecycle()
    with pytest.raises(ValueError, match="flat"):
        submit(ledger, lifecycle, StrategyDecision(stop=AbsoluteStop(95)))
    assert ledger.journal[-1].kind is RecordKind.REJECTION


@pytest.mark.parametrize(
    "side, stop_price, opening",
    [(1, 95, 90), (-1, 105, 110), (1, 100, 100), (-1, 100, 100)],
)
def test_entry_guard_precedes_any_fill_or_fee(
    side: int, stop_price: float, opening: float
) -> None:
    """AFTER_FILL absolute protection cannot start already triggered."""
    ledger, lifecycle = setup_lifecycle()
    submit(
        ledger,
        lifecycle,
        StrategyDecision(CashTarget(side * 1000), AbsoluteStop(stop_price)),
    )
    with pytest.raises(ValueError, match="entry"):
        lifecycle.validate_entry(
            ledger.snapshot(DATES[1], opening), side * 10, opening
        )
    assert not any(r.fill for r in ledger.journal)
    assert ledger.journal[-1].kind is RecordKind.REJECTION
    assert ledger.snapshot(DATES[1], opening).fees == 0


def test_deterministic_identities_and_parent_links() -> None:
    """Equivalent ledgers produce equal immutable records, with no global IDs."""
    journals = []
    for _ in range(2):
        ledger, lifecycle = setup_lifecycle()
        decision_id = submit(
            ledger,
            lifecycle,
            StrategyDecision(CashTarget(1000), AbsoluteStop(95)),
        )
        state = fill(ledger, lifecycle, 10, 100)
        assert state.context.active_stop.stop_id == 2
        assert state.context.active_stop.decision_id == decision_id == 1
        journals.append(ledger.journal)
    assert journals[0] == journals[1]


def test_omitted_stop_means_unchanged_for_existing_target_calls() -> None:
    """Explicit None and omission retain protection without a cancel command."""
    target = CashTarget(500)
    assert StrategyDecision(target, stop=None) == StrategyDecision(target)
    assert StrategyDecision(target).stop is None


@pytest.mark.parametrize("timestamp", [None, pd.NaT, "2026-01-01"])
def test_stop_snapshot_requires_a_real_submission_label(
    timestamp: object,
) -> None:
    """Missing causal labels cannot enter immutable stop context."""
    with pytest.raises(ValueError, match="timestamp"):
        StopSnapshot(
            2, 1, AbsoluteStop(95), None, 1, StopStatus.SUBMITTED, timestamp
        )


@pytest.mark.parametrize("activation", list(StopActivationPolicy))
def test_reversal_resolves_explicit_new_side_attachment(
    activation: StopActivationPolicy,
) -> None:
    """Old long95 cancels; a new short filled120 independently resolves126."""
    ledger, lifecycle = setup_lifecycle(stop_activation_policy=activation)
    submit(
        ledger, lifecycle, StrategyDecision(CashTarget(1000), AbsoluteStop(95))
    )
    original = fill(ledger, lifecycle, 10, 100)
    submit(
        ledger,
        lifecycle,
        StrategyDecision(CashTarget(-1200), EntryRelativeStop(0.05)),
        day=1,
    )
    lifecycle.at_open(ledger.snapshot(DATES[2], 120))
    reversed_state = fill(ledger, lifecycle, -20, 120, day=2)
    new = (
        reversed_state.context.active_stop
        or reversed_state.context.scheduled_stop
    )
    assert new.side == -1
    assert new.price == 126
    assert (
        new.stop_id
        != (
            original.context.active_stop or original.context.scheduled_stop
        ).stop_id
    )
    assert reversed_state.quantity == -10
    if activation is StopActivationPolicy.NEXT_BAR:
        assert reversed_state.context.active_stop is None
        assert new.activation_after == DATES[2]


@pytest.mark.parametrize("side", [1, -1])
def test_relative_rebase_short_and_long_additions_without_fill_do_not_reprice(
    side: int,
) -> None:
    """An adverse mark changes no basis; actual additions rebase from average110."""
    ledger, lifecycle = setup_lifecycle(
        stop_rebase_policy=StopRebasePolicy.RECALCULATE_ON_ADDITION
    )
    submit(
        ledger,
        lifecycle,
        StrategyDecision(CashTarget(side * 1000), EntryRelativeStop(0.05)),
    )
    fill(ledger, lifecycle, side * 10, 100)
    lifecycle.at_open(ledger.snapshot(DATES[2], 120))
    assert ledger.snapshot(DATES[2], 120).context.active_stop.price == (
        95 if side == 1 else 105
    )
    added = fill(ledger, lifecycle, side * 10, 120, day=2)
    assert added.context.active_stop.price == (104.5 if side == 1 else 115.5)


@pytest.mark.parametrize("side", [1, -1])
def test_replacement_touch_equality_and_next_bar_entry_guard(side: int) -> None:
    """Equality is valid for replacement and delayed new entries skip the guard."""
    ledger, lifecycle = setup_lifecycle(
        stop_activation_policy=StopActivationPolicy.NEXT_BAR
    )
    submit(
        ledger,
        lifecycle,
        StrategyDecision(CashTarget(side * 1000), AbsoluteStop(100)),
    )
    lifecycle.validate_entry(ledger.snapshot(DATES[1], 100), side * 10, 100)
    fill(ledger, lifecycle, side * 10, 100)
    submit(ledger, lifecycle, StrategyDecision(stop=AbsoluteStop(100)), day=1)
    lifecycle.at_open(ledger.snapshot(DATES[2], 100))
    assert ledger.snapshot(DATES[2], 100).context.active_stop.price == 100


def test_stop_only_submission_preserves_both_target_context_fields() -> None:
    """Lifecycle updates never schedule an extra target rebalance."""
    ledger, lifecycle = setup_lifecycle()
    decision_id = submit(ledger, lifecycle, StrategyDecision(CashTarget(1000)))
    instruction = TargetInstruction(decision_id, CashTarget(1000))
    ledger.record(
        RecordKind.ACTION,
        AuditLocation(DATES[0], ExecutionPhase.CLOSE, "target context"),
        context=TradingContext(instruction, instruction, ("legacy",)),
    )
    ledger.fill(10, 100, timestamp=DATES[0])
    before = ledger.context
    submit(ledger, lifecycle, StrategyDecision(stop=AbsoluteStop(95)))
    lifecycle.at_open(ledger.snapshot(DATES[1], 100))
    assert replace(ledger.context, active_stop=None) == before
    assert len([r for r in ledger.journal if r.fill]) == 1


def test_cancellation_of_scheduled_stop_and_pending_new_side_attachment() -> (
    None
):
    """An exit can discard all protection without accidentally attaching later."""
    ledger, lifecycle = setup_lifecycle(
        stop_activation_policy=StopActivationPolicy.NEXT_BAR
    )
    submit(
        ledger, lifecycle, StrategyDecision(CashTarget(1000), AbsoluteStop(95))
    )
    fill(ledger, lifecycle, 10, 100)
    submit(
        ledger,
        lifecycle,
        StrategyDecision(CashTarget(-1000), AbsoluteStop(105)),
        day=1,
    )
    before = ledger.context
    lifecycle.cancel(DATES[2], parent_id=before.pending_stop.decision_id)
    assert (
        ledger.context.scheduled_stop
        is ledger.context.pending_stop
        is ledger.context.active_stop
        is None
    )
    assert before.scheduled_stop.price == 95
    assert before.pending_stop.specification == AbsoluteStop(105)


def test_flat_stop_only_can_attach_to_an_already_pending_entry() -> None:
    """A real pending target supplies the entry without a second target command."""
    ledger, lifecycle = setup_lifecycle()
    decision_id = submit(ledger, lifecycle, StrategyDecision(CashTarget(1000)))
    instruction = TargetInstruction(decision_id, CashTarget(1000))
    ledger.record(
        RecordKind.ACTION,
        AuditLocation(DATES[0], ExecutionPhase.CLOSE, "pending entry"),
        context=TradingContext(pending_target=instruction),
    )
    submit(ledger, lifecycle, StrategyDecision(stop=EntryRelativeStop(0.05)))
    state = fill(ledger, lifecycle, 10, 105)
    assert state.context.active_stop.price == 99.75
    assert state.context.pending_target == instruction


@pytest.mark.parametrize("delta", [-10, -20])
def test_fill_invalidates_submitted_old_side_replacement(delta: float) -> None:
    """No submitted old-long stop may outlive its protected holdings."""
    ledger, lifecycle = setup_lifecycle()
    ledger.fill(10, 100, timestamp=DATES[0])
    submit(ledger, lifecycle, StrategyDecision(stop=AbsoluteStop(95)))
    # The lifecycle also handles invalidation before a queued update activates.
    after = fill(ledger, lifecycle, delta, 100)
    assert after.context.pending_stop is None
    assert ledger.journal[-1].kind is RecordKind.CANCELLATION


def test_replacement_equality_uses_exact_close_not_reconstructed_mark() -> None:
    """10*7.77/10 rounds below7.77; a stop equal to the true close is valid."""
    ledger, lifecycle = setup_lifecycle()
    ledger.fill(10, 7.77, timestamp=DATES[0])
    submit(
        ledger, lifecycle, StrategyDecision(stop=AbsoluteStop(7.77)), price=7.77
    )
    lifecycle.at_open(ledger.snapshot(DATES[1], 7.77))
    assert ledger.context.active_stop.price == 7.77
