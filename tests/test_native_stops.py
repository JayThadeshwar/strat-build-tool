"""Native stop acceptance matrix with independent prices, fees and equity."""

from typing import Optional

import pandas as pd
import pytest
from test_event_execution import ScriptedStrategy

from event_execution import EventEngine
from event_strategy import (
    AbsoluteStop,
    CancelStop,
    CashTarget,
    EntryRelativeStop,
    EventConfig,
    RebalancePolicy,
    StopActivationPolicy,
    StopConflictPolicy,
    StopRebasePolicy,
    StrategyDecision,
)
from trading_ledger import ExecutionPhase, RecordKind


def ohlc(rows: list[tuple]) -> pd.DataFrame:
    """Build explicit open/high/low/close observations, without inferred ranges."""
    return pd.DataFrame(
        rows,
        columns=["open", "high", "low", "close"],
        dtype=float,
        index=pd.date_range("2024-01-01", periods=len(rows), name="date"),
    )


def execute(
    rows: list[tuple],
    decisions: tuple[Optional[StrategyDecision], ...],
    **settings: object,
) -> tuple:
    """Reuse the prescribed callback and real engine with isolated settings."""
    config = EventConfig(
        **{
            "initial_capital": 10000,
            "transaction_cost_bps": 0,
            "rebalance_policy": RebalancePolicy.ON_DECISION,
            **settings,
        }
    )
    strategy = ScriptedStrategy(config, decisions)
    engine = EventEngine(config)
    portfolio = engine.run(strategy, ohlc(rows))
    return portfolio, engine.journal, strategy.observations


@pytest.mark.parametrize(
    "policy, quantities, equity, prices",
    [
        (StopActivationPolicy.AFTER_FILL, [0, 0, 0], 9947.5, [105, 99.75]),
        (StopActivationPolicy.NEXT_BAR, [0, 10, 0], 9850, [105, 90]),
    ],
)
def test_long_entry_activation_and_delayed_gap(
    policy: StopActivationPolicy, quantities: list, equity: float, prices: list
) -> None:
    """105 entry resolves 99.75; delayed protection instead fills the 90 gap."""
    portfolio, journal, observations = execute(
        [(100, 100, 100, 100), (105, 106, 98, 100), (90, 100, 89, 100)],
        (StrategyDecision(CashTarget(1050), EntryRelativeStop(0.05)),),
        stop_activation_policy=policy,
    )
    fills = [r for r in journal if r.fill]
    assert [r.fill.price for r in fills] == prices
    assert [r.fill.quantity for r in fills] == [10, -10]
    assert portfolio.quantity.tolist() == quantities
    assert portfolio.iloc[-1].portfolio_value == equity
    entry_stop = fills[1].context_before.active_stop
    assert entry_stop.price == 99.75
    assert entry_stop.side == 1
    trigger = journal[fills[1].location.parent_id - 1]
    assert trigger.location.reason == "stop triggered"
    assert trigger.location.parent_id == entry_stop.stop_id
    assert observations[-1][1].context.active_target is None
    assert observations[-1][1].context.pending_target is None
    assert observations[-1][1].context.active_stop is None


@pytest.mark.parametrize(
    "side, final_bar, exit_price, equity",
    [
        (1, (100, 101, 95, 100), 95, 9950),
        (1, (90, 100, 89, 100), 90, 9900),
        (-1, (100, 105, 99, 100), 105, 9950),
        (-1, (110, 111, 100, 100), 110, 9900),
    ],
)
def test_exact_touch_and_adverse_gap_both_sides(
    side: int, final_bar: tuple, exit_price: float, equity: float
) -> None:
    """Touches exit at the stop; gaps exit at open for the full net quantity."""
    portfolio, journal, _ = execute(
        [(100, 100, 100, 100)] * 2 + [final_bar],
        (StrategyDecision(CashTarget(side * 1000), EntryRelativeStop(0.05)),),
    )
    fills = [r.fill for r in journal if r.fill]
    assert [(f.quantity, f.price) for f in fills] == [
        (side * 10, 100),
        (-side * 10, exit_price),
    ]
    assert portfolio.iloc[-1].portfolio_value == equity
    assert portfolio.iloc[-1].quantity == 0


@pytest.mark.parametrize(
    "side, stop, price",
    [(1, 95, 90), (1, 95, 95), (-1, 105, 110), (-1, 105, 105)],
)
def test_invalid_immediate_entry_rejects_before_any_fee(
    side: int, stop: float, price: float
) -> None:
    """A new crossed absolute entry rejects before committing either fill."""
    config = EventConfig(initial_capital=10000, transaction_cost_bps=10)
    engine = EventEngine(config)
    strategy = ScriptedStrategy(
        config, (StrategyDecision(CashTarget(side * 1000), AbsoluteStop(stop)),)
    )
    with pytest.raises(
        ValueError, match="entry absolute stop already triggered"
    ):
        engine.run(strategy, ohlc([(100, 100, 100, 100), (price,) * 4]))
    assert not any(r.fill for r in engine.journal)
    rejected = engine.journal[-1]
    assert rejected.kind is RecordKind.REJECTION
    assert rejected.location.phase is ExecutionPhase.OPENING
    assert rejected.after.cash == 10000
    assert rejected.after.fees == 0
    assert rejected.context_after.pending_stop.specification == AbsoluteStop(
        stop
    )


@pytest.mark.parametrize("activation", list(StopActivationPolicy))
@pytest.mark.parametrize("side", [1, -1])
def test_replacement_gap_activates_without_extra_delay(
    activation: StopActivationPolicy, side: int
) -> None:
    """A valid close replacement exits 20 units at the gap, with one exit fee."""
    old, new, gap = (90, 95, 92) if side == 1 else (110, 105, 108)
    portfolio, journal, _ = execute(
        [(100,) * 4, (100,) * 4, (gap,) * 4],
        (
            StrategyDecision(CashTarget(side * 2000), AbsoluteStop(old)),
            StrategyDecision(stop=AbsoluteStop(new)),
        ),
        transaction_cost_bps=10,
        stop_activation_policy=activation,
    )
    fills = [r for r in journal if r.fill]
    assert [(r.fill.quantity, r.fill.price) for r in fills] == [
        (side * 20, 100),
        (-side * 20, gap),
    ]
    assert fills[-1].fill.fee == pytest.approx(1.84 if side == 1 else 2.16)
    assert portfolio.iloc[-1].portfolio_value == pytest.approx(
        9836.16 if side == 1 else 9835.84
    )
    assert fills[-1].context_before.active_stop.price == new
    assert any(r.location.reason == "stop replaced" for r in journal)


@pytest.mark.parametrize("policy", list(StopRebasePolicy))
@pytest.mark.parametrize("absolute", [False, True])
def test_addition_protects_net_quantity_then_partial_reduction(
    policy: StopRebasePolicy, absolute: bool
) -> None:
    """10@100 + 10@120 average 110; a reduction preserves 95 or 104.5."""
    stop = AbsoluteStop(95) if absolute else EntryRelativeStop(0.05)
    expected = (
        104.5
        if not absolute and policy is StopRebasePolicy.RECALCULATE_ON_ADDITION
        else 95
    )
    portfolio, journal, observations = execute(
        [(100,) * 4, (100,) * 4, (120,) * 4, (120,) * 4, (120, 120, 90, 110)],
        (
            StrategyDecision(CashTarget(1000), stop),
            StrategyDecision(CashTarget(2400)),
            StrategyDecision(CashTarget(1200)),
        ),
        stop_rebase_policy=policy,
    )
    assert observations[2][1].quantity == 20
    assert observations[2][1].average_entry == 110
    assert observations[2][1].context.active_stop.price == expected
    assert observations[3][1].quantity == 10
    assert observations[3][1].context.active_stop.price == expected
    fills = [r.fill for r in journal if r.fill]
    assert [(f.quantity, f.price) for f in fills] == [
        (10, 100),
        (10, 120),
        (-10, 120),
        (-10, expected),
    ]
    assert portfolio.iloc[-1].portfolio_value == (
        10045 if expected == 104.5 else 9950
    )


@pytest.mark.parametrize("policy", list(StopConflictPolicy))
def test_opening_conflict_real_stop_orders_fills(
    policy: StopConflictPolicy,
) -> None:
    """A replacement active at open exits before/after the pending increase."""
    portfolio, journal, observations = execute(
        [(100,) * 4, (100,) * 4, (92,) * 4, (100,) * 4],
        (
            StrategyDecision(CashTarget(2000), AbsoluteStop(90)),
            StrategyDecision(CashTarget(3680), AbsoluteStop(95)),
        ),
        stop_conflict_policy=policy,
        rebalance_policy=RebalancePolicy.EVERY_BAR,
        transaction_cost_bps=10,
    )
    fills = [r.fill for r in journal if r.fill]
    expected = (
        [(20, 100), (-20, 92)]
        if policy is StopConflictPolicy.STOP_FIRST
        else [(20, 100), (20, 92), (-40, 92)]
    )
    assert [(f.quantity, f.price) for f in fills] == expected
    assert portfolio.iloc[-1].portfolio_value == pytest.approx(
        9836.16 if policy is StopConflictPolicy.STOP_FIRST else 9832.48
    )
    assert observations[-1][1].context.active_target is None
    assert observations[-1][1].context.active_stop is None


@pytest.mark.parametrize(
    "field, value",
    [
        ("high", None),
        ("low", None),
        ("high", float("inf")),
        ("low", -1),
        ("high", 99),
        ("low", 101),
    ],
)
def test_protected_ohlc_fails_before_entry_fill(
    field: str, value: object
) -> None:
    """Native protection must reject missing/inconsistent ranges before fees."""
    config = EventConfig(initial_capital=10000, transaction_cost_bps=10)
    engine = EventEngine(config)
    strategy = ScriptedStrategy(
        config, (StrategyDecision(CashTarget(1000), AbsoluteStop(95)),)
    )
    data = ohlc([(100,) * 4] * 2)
    data.loc[data.index[1], field] = value
    with pytest.raises(ValueError, match="protected.*OHLC"):
        engine.run(strategy, data)
    assert not any(r.fill for r in engine.journal)
    assert engine.journal[-1].kind is RecordKind.REJECTION
    assert engine.journal[-1].location.timestamp == data.index[1]
    assert engine.journal[-1].after.fees == 0
    assert engine.journal[-1].context_after.pending_stop.price is None


@pytest.mark.parametrize("policy", list(StopConflictPolicy))
def test_invalid_protected_range_precedes_pending_increase(
    policy: StopConflictPolicy,
) -> None:
    """Existing protection validates range before either opening operation."""
    config = EventConfig(
        initial_capital=10000,
        transaction_cost_bps=0,
        stop_conflict_policy=policy,
    )
    engine = EventEngine(config)
    strategy = ScriptedStrategy(
        config,
        (
            StrategyDecision(CashTarget(1000), AbsoluteStop(95)),
            StrategyDecision(CashTarget(2000)),
        ),
    )
    data = ohlc([(100,) * 4, (100,) * 4, (100, 99, 98, 100)])
    with pytest.raises(ValueError, match="protected.*OHLC"):
        engine.run(strategy, data)
    assert [r.fill.quantity for r in engine.journal if r.fill] == [10]
    assert engine.journal[-1].context_after.pending_target.target == CashTarget(
        2000
    )


def test_unprotected_and_delayed_entry_bars_do_not_require_ranges() -> None:
    """Invalid unused ranges never retroactively affect earlier callbacks."""
    portfolio, journal, observations = execute(
        [(100, None, None, 100), (100, None, None, 100), (90, 91, 89, 90)],
        (StrategyDecision(CashTarget(1000), AbsoluteStop(95)),),
        stop_activation_policy=StopActivationPolicy.NEXT_BAR,
    )
    assert portfolio.quantity.tolist() == [0, 10, 0]
    assert portfolio.iloc[-1].portfolio_value == 9900
    assert observations[1][1].context.scheduled_stop.price == 95
    assert [r.fill.price for r in journal if r.fill] == [100, 90]


@pytest.mark.parametrize("policy", list(StopActivationPolicy))
def test_cancel_at_open_removes_range_requirement_and_stop(
    policy: StopActivationPolicy,
) -> None:
    """Cancellation takes effect next open, even before delayed activation."""
    portfolio, journal, observations = execute(
        [(100,) * 4, (100,) * 4, (90, None, None, 90)],
        (
            StrategyDecision(CashTarget(1000), AbsoluteStop(95)),
            StrategyDecision(stop=CancelStop()),
        ),
        stop_activation_policy=policy,
    )
    assert portfolio.quantity.tolist() == [0, 10, 10]
    assert portfolio.iloc[-1].portfolio_value == 9900
    assert len([r for r in journal if r.fill]) == 1
    assert (
        observations[1][1].context.active_stop is not None
        or observations[1][1].context.scheduled_stop is not None
    )
    assert observations[2][1].context.active_stop is None
    assert observations[2][1].context.scheduled_stop is None
    cancellations = [
        r for r in journal if r.location.reason == "stop cancelled"
    ]
    assert len(cancellations) == 1
    assert cancellations[0].location.timestamp == pd.Timestamp("2024-01-03")
    assert cancellations[0].location.phase is ExecutionPhase.OPENING


@pytest.mark.parametrize(
    "command", [AbsoluteStop(96), EntryRelativeStop(0.04), CancelStop()]
)
def test_final_stop_only_action_unfilled_retains_old_protection(
    command: object,
) -> None:
    """Final close actions cannot modify the completed bar or disappear."""
    _, journal, observations = execute(
        [(100,) * 4] * 2,
        (
            StrategyDecision(CashTarget(1000), AbsoluteStop(95)),
            StrategyDecision(stop=command),
        ),
    )
    final = journal[-1]
    assert final.kind is RecordKind.UNFILLED
    assert final.location.phase is ExecutionPhase.FINAL
    assert final.context_after.active_stop.price == 95
    assert final.context_after.pending_stop.specification == command
    assert final.context_after.pending_target is None
    origin = journal[final.location.parent_id - 1]
    assert origin.decision == StrategyDecision(stop=command)
    assert observations[-1][1].context.pending_stop is None


def test_final_scheduled_stop_is_reported_without_liquidation() -> None:
    """A final entry keeps its inactive protection with an unfilled audit."""
    portfolio, journal, _ = execute(
        [(100,) * 4] * 2,
        (StrategyDecision(CashTarget(1000), AbsoluteStop(95)),),
        stop_activation_policy=StopActivationPolicy.NEXT_BAR,
    )
    assert portfolio.iloc[-1].quantity == 10
    assert journal[-1].kind is RecordKind.UNFILLED
    assert journal[-1].context_after.scheduled_stop.price == 95
    assert journal[-1].context_after.active_stop is None
    assert len([r for r in journal if r.fill]) == 1


@pytest.mark.parametrize("rebalance", list(RebalancePolicy))
def test_stop_only_does_not_resubmit_target_or_duplicate_automatic_fill(
    rebalance: RebalancePolicy,
) -> None:
    """A replacement changes protection; EVERY_BAR independently adds units."""
    portfolio, journal, observations = execute(
        [(100,) * 4, (100,) * 4, (80,) * 4],
        (
            StrategyDecision(CashTarget(1000), AbsoluteStop(70)),
            StrategyDecision(stop=AbsoluteStop(75)),
        ),
        rebalance_policy=rebalance,
    )
    fills = [r.fill for r in journal if r.fill]
    assert [f.quantity for f in fills] == (
        [10, 2.5] if rebalance is RebalancePolicy.EVERY_BAR else [10]
    )
    assert portfolio.iloc[-1].portfolio_value == 9800
    assert observations[-1][1].context.active_stop.price == 75
    targets = [
        r for r in journal if r.location.reason == "queue target for next open"
    ]
    assert len(targets) == 1
    stop_decision = [r for r in journal if r.decision][-1]
    assert stop_decision.decision.target is None
    assert all(
        r.location.parent_id != stop_decision.record_id
        for r in journal
        if r.fill
    )


@pytest.mark.parametrize("policy", list(StopConflictPolicy))
@pytest.mark.parametrize("activation", list(StopActivationPolicy))
@pytest.mark.parametrize("new_stop", [False, True])
def test_reversal_cancels_old_side_and_resolves_new_attachment(
    policy: StopConflictPolicy, activation: StopActivationPolicy, new_stop: bool
) -> None:
    """Reversing never tests a long stop on a new short, active or delayed."""
    portfolio, journal, observations = execute(
        [(100,) * 4, (100,) * 4, (100, 105, 99, 100), (110,) * 4],
        (
            StrategyDecision(CashTarget(1000), AbsoluteStop(95)),
            StrategyDecision(
                CashTarget(-1000), EntryRelativeStop(0.05) if new_stop else None
            ),
        ),
        stop_conflict_policy=policy,
        stop_activation_policy=activation,
    )
    fills = [r.fill for r in journal if r.fill]
    expected = [(10, 100), (-10, 100), (-10, 100)]
    if new_stop:
        expected.append(
            (10, 105 if activation is StopActivationPolicy.AFTER_FILL else 110)
        )
    assert [(f.quantity, f.price) for f in fills] == expected
    assert portfolio.iloc[-1].quantity == (0 if new_stop else -10)
    assert portfolio.iloc[-1].portfolio_value == (
        9950
        if new_stop and activation is StopActivationPolicy.AFTER_FILL
        else 9900
    )
    assert observations[-1][1].context.active_stop is None
    assert observations[-1][1].context.scheduled_stop is None
    assert any(
        r.location.reason == "closed or reversed: stop cancelled"
        for r in journal
    )


@pytest.mark.parametrize("policy", list(StopConflictPolicy))
def test_old_stop_conflict_cancels_or_executes_reversal_attachment(
    policy: StopConflictPolicy,
) -> None:
    """STOP_FIRST cancels a new-side attachment; TARGET_FIRST protects it."""
    portfolio, journal, _ = execute(
        [(100,) * 4, (100,) * 4, (90, 94.5, 89, 90)],
        (
            StrategyDecision(CashTarget(1000), AbsoluteStop(95)),
            StrategyDecision(CashTarget(-900), EntryRelativeStop(0.05)),
        ),
        stop_conflict_policy=policy,
    )
    fills = [r.fill for r in journal if r.fill]
    expected = [(10, 100), (-10, 90)]
    if policy is StopConflictPolicy.TARGET_FIRST:
        expected += [(-10, 90), (10, 94.5)]
    assert [(f.quantity, f.price) for f in fills] == expected
    assert portfolio.iloc[-1].portfolio_value == (
        9900 if policy is StopConflictPolicy.STOP_FIRST else 9855
    )
    assert journal[-1].context_after.pending_stop is None


@pytest.mark.parametrize("policy", list(StopConflictPolicy))
def test_intrabar_exit_preserves_opening_fill_and_both_costs(
    policy: StopConflictPolicy,
) -> None:
    """Intrabar protection cannot cancel an already committed opening fill."""
    portfolio, journal, _ = execute(
        [(100,) * 4, (100, 101, 94, 100), (100,) * 4],
        (StrategyDecision(CashTarget(2000), AbsoluteStop(95)),),
        stop_conflict_policy=policy,
        transaction_cost_bps=10,
        rebalance_policy=RebalancePolicy.EVERY_BAR,
    )
    fills = [r for r in journal if r.fill]
    assert [(r.fill.quantity, r.fill.price, r.fill.fee) for r in fills] == [
        (20, 100, 2),
        (-20, 95, 1.9000000000000001),
    ]
    assert [r.location.phase for r in fills] == [
        ExecutionPhase.OPENING,
        ExecutionPhase.INTRABAR,
    ]
    assert portfolio.iloc[-1].portfolio_value == pytest.approx(9896.1)
    assert portfolio.iloc[-1].fees == pytest.approx(3.9)
    assert portfolio.quantity.tolist() == [0, 0, 0]


@pytest.mark.parametrize(
    "side, rebase, expected, equity",
    [
        (1, StopRebasePolicy.KEEP_PRICE, 50, 9425),
        (-1, StopRebasePolicy.KEEP_PRICE, 150, 9325),
        (1, StopRebasePolicy.RECALCULATE_ON_ADDITION, 48, 9400),
        (-1, StopRebasePolicy.RECALCULATE_ON_ADDITION, 144, 9400),
    ],
)
def test_automatic_additions_rebase_and_protect_all_units(
    side: int, rebase: StopRebasePolicy, expected: float, equity: float
) -> None:
    """A 1000 cash target adds 2.5 units at 80; basis is 96, no new decision."""
    portfolio, journal, observations = execute(
        [(100,) * 4, (100,) * 4, (80,) * 4, (80, 151, 47, 80)],
        (StrategyDecision(CashTarget(side * 1000), EntryRelativeStop(0.5)),),
        stop_rebase_policy=rebase,
        rebalance_policy=RebalancePolicy.EVERY_BAR,
    )
    assert observations[2][1].quantity == side * 12.5
    assert observations[2][1].average_entry == 96
    assert observations[2][1].context.active_stop.price == expected
    fills = [r.fill for r in journal if r.fill]
    assert [(f.quantity, f.price) for f in fills] == [
        (side * 10, 100),
        (side * 2.5, 80),
        (-side * 12.5, expected),
    ]
    assert portfolio.iloc[-1].portfolio_value == equity
    rebases = [r for r in journal if r.location.reason == "stop rebased"]
    assert len(rebases) == (
        1 if rebase is StopRebasePolicy.RECALCULATE_ON_ADDITION else 0
    )


@pytest.mark.parametrize("side", [1, -1])
def test_rebased_crossed_stop_exits_at_open_not_rebased_price(
    side: int,
) -> None:
    """TARGET_FIRST records the addition before its still-crossed stop exit."""
    gap = 90 if side == 1 else 112
    portfolio, journal, _ = execute(
        [(100,) * 4, (100,) * 4, (gap,) * 4],
        (
            StrategyDecision(CashTarget(side * 1000), EntryRelativeStop(0.05)),
            StrategyDecision(CashTarget(side * 20 * gap)),
        ),
        stop_conflict_policy=StopConflictPolicy.TARGET_FIRST,
        stop_rebase_policy=StopRebasePolicy.RECALCULATE_ON_ADDITION,
    )
    fills = [r for r in journal if r.fill]
    assert [(r.fill.quantity, r.fill.price) for r in fills] == [
        (side * 10, 100),
        (side * 10, gap),
        (-side * 20, gap),
    ]
    assert fills[-1].context_before.active_stop.price == (
        90.25 if side == 1 else 111.30000000000001
    )
    assert fills[-1].location.phase is ExecutionPhase.OPENING
    assert portfolio.iloc[-1].portfolio_value == (9900 if side == 1 else 9880)


@pytest.mark.parametrize("side", [1, -1])
def test_new_close_decision_after_stop_can_reenter_only_next_open(
    side: int,
) -> None:
    """Cancellation after an exit is a no-op; fresh targets wait for next open."""
    touch = (100, 106, 94, 100)
    portfolio, journal, _ = execute(
        [(100,) * 4, touch, (100,) * 4, (100,) * 4],
        (
            StrategyDecision(CashTarget(side * 1000), EntryRelativeStop(0.05)),
            StrategyDecision(CashTarget(side * 500), CancelStop()),
        ),
        rebalance_policy=RebalancePolicy.EVERY_BAR,
    )
    assert portfolio.quantity.tolist() == [0, 0, side * 5, side * 5]
    fills = [r for r in journal if r.fill]
    assert [r.location.timestamp.day for r in fills] == [2, 2, 3]
    assert [r.fill.quantity for r in fills] == [side * 10, -side * 10, side * 5]
    assert portfolio.iloc[-1].portfolio_value == 9950
    assert any(
        r.location.reason == "stop cancellation: protection absent"
        for r in journal
    )


@pytest.mark.parametrize("activation", list(StopActivationPolicy))
@pytest.mark.parametrize("policy", list(StopConflictPolicy))
def test_target_close_invalidates_protection_without_new_side(
    activation: StopActivationPolicy, policy: StopConflictPolicy
) -> None:
    """A close clears active/scheduled protection; later holdings need a stop."""
    portfolio, journal, observations = execute(
        [(100,) * 4] * 3 + [(90,) * 4],
        (
            StrategyDecision(CashTarget(1000), AbsoluteStop(95)),
            StrategyDecision(CashTarget(0)),
            StrategyDecision(CashTarget(-900)),
        ),
        stop_conflict_policy=policy,
        stop_activation_policy=activation,
    )
    assert portfolio.quantity.tolist() == [0, 10, 0, -10]
    assert observations[2][1].context.active_stop is None
    assert observations[2][1].context.scheduled_stop is None
    assert observations[2][1].context.pending_stop is None
    assert [r.fill.portion for r in journal if r.fill] == [
        "open",
        "close",
        "open",
    ]


@pytest.mark.parametrize("side", [1, -1])
def test_relative_replacement_uses_current_basis_and_close_equality(
    side: int,
) -> None:
    """A resolved replacement equal to close is valid and triggers next open."""
    close = 95 if side == 1 else 105
    portfolio, journal, observations = execute(
        [
            (100,) * 4,
            (100, max(100, close), min(100, close), close),
            (close,) * 4,
        ],
        (
            StrategyDecision(CashTarget(side * 1000)),
            StrategyDecision(stop=EntryRelativeStop(0.05)),
        ),
    )
    assert observations[1][1].context.active_stop is None
    fills = [r.fill for r in journal if r.fill]
    assert [(f.quantity, f.price) for f in fills] == [
        (side * 10, 100),
        (-side * 10, close),
    ]
    assert portfolio.iloc[-1].portfolio_value == 9950


@pytest.mark.parametrize("side, stop", [(1, 101), (-1, 99)])
def test_invalid_existing_replacement_keeps_old_stop_and_linked_rejection(
    side: int, stop: float
) -> None:
    """A beyond-close replacement rejects at submission with prior state intact."""
    config = EventConfig(initial_capital=10000, transaction_cost_bps=0)
    engine = EventEngine(config)
    old = 90 if side == 1 else 110
    decision = StrategyDecision(stop=AbsoluteStop(stop))
    strategy = ScriptedStrategy(
        config,
        (
            StrategyDecision(CashTarget(side * 1000), AbsoluteStop(old)),
            decision,
        ),
    )
    with pytest.raises(ValueError, match="replacement is beyond"):
        engine.run(strategy, ohlc([(100,) * 4] * 3))
    rejected = engine.journal[-1]
    assert rejected.kind is RecordKind.REJECTION
    assert rejected.context_after.active_stop.price == old
    assert (
        len([r for r in engine.journal if r.kind is RecordKind.REJECTION]) == 1
    )
    assert engine.journal[rejected.location.parent_id - 1].decision == decision
    assert len([r for r in engine.journal if r.fill]) == 1


@pytest.mark.parametrize("policy", list(StopConflictPolicy))
@pytest.mark.parametrize("side, stop", [(1, 95), (-1, 105)])
def test_target_funding_rejection_references_target_with_active_stop(
    policy: StopConflictPolicy, side: int, stop: float
) -> None:
    """An unfunded target belongs to its decision, not earlier protection."""
    config = EventConfig(
        initial_capital=1000,
        transaction_cost_bps=0,
        rebalance_policy=RebalancePolicy.ON_DECISION,
        stop_conflict_policy=policy,
    )
    engine = EventEngine(config)
    decision = StrategyDecision(CashTarget(side * 2000))
    strategy = ScriptedStrategy(
        config,
        (
            StrategyDecision(CashTarget(side * 500), AbsoluteStop(stop)),
            decision,
        ),
    )
    data = ohlc([(100,) * 4] * 3)
    with pytest.raises(ValueError, match="Cash target exceeds post-fee equity"):
        engine.run(strategy, data)
    rejected = engine.journal[-1]
    assert rejected.kind is RecordKind.REJECTION
    assert rejected.location.phase is ExecutionPhase.OPENING
    assert rejected.location.timestamp == data.index[2]
    assert engine.journal[rejected.location.parent_id - 1].decision == decision
    assert sum(r.kind is RecordKind.REJECTION for r in engine.journal) == 1
    assert [
        (r.fill.quantity, r.fill.price) for r in engine.journal if r.fill
    ] == [(side * 5, 100)]
    assert rejected.after.quantity == side * 5
    assert rejected.after.cash == (500 if side == 1 else 1500)
    assert rejected.after.cash + rejected.after.quantity * 100 == 1000
    assert rejected.after.fees == 0
    assert rejected.context_after.active_stop.price == stop


@pytest.mark.parametrize("policy", list(StopConflictPolicy))
def test_stop_exit_funding_rejection_references_stop_only_decision(
    policy: StopConflictPolicy,
) -> None:
    """An unaffordable stop exit retains its distinct stop-only origin."""
    config = EventConfig(
        initial_capital=1000,
        transaction_cost_bps=10000,
        rebalance_policy=RebalancePolicy.ON_DECISION,
        stop_conflict_policy=policy,
    )
    engine = EventEngine(config)
    decision = StrategyDecision(stop=AbsoluteStop(105))
    strategy = ScriptedStrategy(
        config, (StrategyDecision(CashTarget(-400)), decision)
    )
    with pytest.raises(ValueError, match="equity"):
        engine.run(strategy, ohlc([(100,) * 4] * 2 + [(130,) * 4]))
    rejected = engine.journal[-1]
    assert rejected.kind is RecordKind.REJECTION
    assert engine.journal[rejected.location.parent_id - 1].decision == decision
    assert sum(r.kind is RecordKind.REJECTION for r in engine.journal) == 1
    assert [
        (r.fill.quantity, r.fill.fee) for r in engine.journal if r.fill
    ] == [(-4, 400)]
    # The 120 gap loss leaves 480 equity, insufficient for the 520 exit fee.
    assert rejected.after.cash + rejected.after.quantity * 130 == 480
    assert rejected.after.cash == 1000
    assert rejected.after.quantity == -4
    assert rejected.after.fees == 400


def test_failed_stop_exit_with_pending_reversal_uses_triggering_decision() -> (
    None
):
    """BUG-0023: failed old-side exit belongs to decision 2, not reversal 9."""
    config = EventConfig(
        initial_capital=1000,
        transaction_cost_bps=10000,
        rebalance_policy=RebalancePolicy.ON_DECISION,
        stop_conflict_policy=StopConflictPolicy.STOP_FIRST,
    )
    engine = EventEngine(config)
    entry = StrategyDecision(CashTarget(-400), AbsoluteStop(105))
    reversal = StrategyDecision(CashTarget(100), AbsoluteStop(90))
    strategy = ScriptedStrategy(config, (entry, reversal))
    data = ohlc([(100,) * 4, (100,) * 4, (130,) * 4])
    with pytest.raises(ValueError, match="equity"):
        engine.run(strategy, data)
    journal = engine.journal
    assert journal[1].decision == entry
    assert journal[8].decision == reversal
    rejected = journal[-1]
    assert rejected.kind is RecordKind.REJECTION
    assert rejected.location.timestamp == data.index[2]
    assert rejected.location.phase is ExecutionPhase.OPENING
    assert sum(r.kind is RecordKind.REJECTION for r in journal) == 1
    assert [
        (r.fill.quantity, r.fill.price, r.fill.fee) for r in journal if r.fill
    ] == [(-4, 100, 400)]
    # The opening mark loses 120; the refused 520 fee must not be debited.
    assert rejected.before == rejected.after
    assert rejected.after.cash == 1000
    assert rejected.after.quantity == -4
    assert rejected.after.cash + rejected.after.quantity * 130 == 480
    assert rejected.after.fees == 400
    assert rejected.after.average_entry == 100
    assert rejected.after.gross_realized_pnl == 0
    assert rejected.context_after.active_stop.price == 105
    assert rejected.context_after.active_stop.decision_id == 2
    assert rejected.context_after.pending_stop.decision_id == 9
    assert rejected.context_after.pending_target.decision_id == 9
    trigger = journal[-2]
    assert trigger.location.reason == "stop triggered"
    assert (
        trigger.location.parent_id == rejected.context_after.active_stop.stop_id
    )
    assert rejected.location.parent_id == 2


@pytest.mark.parametrize("policy", list(StopConflictPolicy))
@pytest.mark.parametrize("replacement", [False, True])
def test_intrabar_stop_rejection_after_noop_target_keeps_stop_origin(
    policy: StopConflictPolicy, replacement: bool
) -> None:
    """An opening target cannot take ownership of a later failed stop exit."""
    config = EventConfig(
        initial_capital=1000,
        transaction_cost_bps=10000,
        rebalance_policy=RebalancePolicy.ON_DECISION,
        stop_conflict_policy=policy,
    )
    engine = EventEngine(config)
    entry = StrategyDecision(CashTarget(-400), AbsoluteStop(130))
    update = StrategyDecision(
        CashTarget(-400), AbsoluteStop(130) if replacement else None
    )
    strategy = ScriptedStrategy(config, (entry, update))
    data = ohlc([(100,) * 4, (100,) * 4, (100, 130, 100, 100)])
    with pytest.raises(ValueError, match="equity"):
        engine.run(strategy, data)
    journal = engine.journal
    rejected = journal[-1]
    assert rejected.kind is RecordKind.REJECTION
    assert rejected.location.phase is ExecutionPhase.INTRABAR
    assert rejected.location.timestamp == data.index[2]
    assert journal[rejected.location.parent_id - 1].decision == (
        update if replacement else entry
    )
    assert sum(r.kind is RecordKind.REJECTION for r in journal) == 1
    assert [
        (r.fill.quantity, r.fill.price, r.fill.fee) for r in journal if r.fill
    ] == [(-4, 100, 400)]
    assert rejected.before == rejected.after
    assert rejected.after.cash == 1000
    assert rejected.after.quantity == -4
    assert rejected.after.cash + rejected.after.quantity * 130 == 480
    assert rejected.after.fees == 400
    assert rejected.after.average_entry == 100
    assert rejected.after.gross_realized_pnl == 0
    assert rejected.context_after.pending_target is None
    assert rejected.context_after.pending_stop is None
    assert rejected.context_after.active_stop.price == 130
    assert (
        journal[rejected.context_after.active_target.decision_id - 1].decision
        == update
    )
    assert journal[-2].location.reason == "stop triggered"


@pytest.mark.parametrize("policy", list(StopConflictPolicy))
def test_failed_replacement_gap_exit_references_activated_replacement(
    policy: StopConflictPolicy,
) -> None:
    """A valid replacement activates across the gap and owns its failed exit."""
    config = EventConfig(
        initial_capital=1000,
        transaction_cost_bps=10000,
        rebalance_policy=RebalancePolicy.ON_DECISION,
        stop_conflict_policy=policy,
    )
    engine = EventEngine(config)
    replacement = StrategyDecision(stop=AbsoluteStop(130))
    strategy = ScriptedStrategy(
        config,
        (StrategyDecision(CashTarget(-400), AbsoluteStop(105)), replacement),
    )
    data = ohlc([(100,) * 4, (100,) * 4, (130,) * 4])
    with pytest.raises(ValueError, match="equity"):
        engine.run(strategy, data)
    journal = engine.journal
    rejected = journal[-1]
    assert rejected.kind is RecordKind.REJECTION
    assert rejected.location.phase is ExecutionPhase.OPENING
    assert rejected.location.timestamp == data.index[2]
    assert journal[rejected.location.parent_id - 1].decision == replacement
    assert sum(r.kind is RecordKind.REJECTION for r in journal) == 1
    assert [
        (r.fill.quantity, r.fill.price, r.fill.fee) for r in journal if r.fill
    ] == [(-4, 100, 400)]
    assert rejected.before == rejected.after
    assert rejected.after.cash == 1000
    assert rejected.after.quantity == -4
    assert rejected.after.cash + rejected.after.quantity * 130 == 480
    assert rejected.after.fees == 400
    assert rejected.context_after.active_stop.price == 130
    assert rejected.context_after.pending_stop is None
    assert journal[-2].location.reason == "stop triggered"


@pytest.mark.parametrize(
    "policy, command",
    [
        (StopConflictPolicy.TARGET_FIRST, AbsoluteStop(90)),
        (StopConflictPolicy.STOP_FIRST, CancelStop()),
        (StopConflictPolicy.TARGET_FIRST, CancelStop()),
    ],
)
def test_reversal_funding_failure_after_target_priority_or_stop_cancellation(
    policy: StopConflictPolicy, command: object
) -> None:
    """An untriggered/cancelled stop cannot own a failed reversal target."""
    config = EventConfig(
        initial_capital=1000,
        transaction_cost_bps=10000,
        rebalance_policy=RebalancePolicy.ON_DECISION,
        stop_conflict_policy=policy,
    )
    engine = EventEngine(config)
    reversal = StrategyDecision(CashTarget(100), command)
    strategy = ScriptedStrategy(
        config,
        (StrategyDecision(CashTarget(-400), AbsoluteStop(105)), reversal),
    )
    data = ohlc([(100,) * 4, (100,) * 4, (130,) * 4])
    with pytest.raises(ValueError, match="Cash target exceeds post-fee equity"):
        engine.run(strategy, data)
    journal = engine.journal
    rejected = journal[-1]
    assert rejected.kind is RecordKind.REJECTION
    assert rejected.location.phase is ExecutionPhase.OPENING
    assert rejected.location.timestamp == data.index[2]
    assert journal[rejected.location.parent_id - 1].decision == reversal
    assert sum(r.kind is RecordKind.REJECTION for r in journal) == 1
    assert not any(r.location.reason == "stop triggered" for r in journal)
    assert [
        (r.fill.quantity, r.fill.price, r.fill.fee) for r in journal if r.fill
    ] == [(-4, 100, 400)]
    assert rejected.before == rejected.after
    assert rejected.after.cash == 1000
    assert rejected.after.quantity == -4
    assert rejected.after.cash + rejected.after.quantity * 130 == 480
    assert rejected.after.fees == 400
    if isinstance(command, CancelStop):
        assert rejected.context_after.active_stop is None
        assert rejected.context_after.pending_stop is None
    else:
        assert rejected.context_after.active_stop.price == 105
        assert rejected.context_after.pending_stop.specification == command


@pytest.mark.parametrize(
    "price, fees, error", [(130, 10000, "equity"), (400, 0, "equity")]
)
def test_stop_exit_does_not_waive_genuine_deficits(
    price: float, fees: float, error: str
) -> None:
    """Native gaps retain negative-equity and unaffordable exit-fee failures."""
    config = EventConfig(
        initial_capital=1000,
        transaction_cost_bps=fees,
        rebalance_policy=RebalancePolicy.ON_DECISION,
    )
    engine = EventEngine(config)
    strategy = ScriptedStrategy(
        config, (StrategyDecision(CashTarget(-400), AbsoluteStop(105)),)
    )
    with pytest.raises(ValueError, match=error):
        engine.run(strategy, ohlc([(100,) * 4, (100,) * 4, (price,) * 4]))
    assert len([r for r in engine.journal if r.fill]) == 1
    assert engine.journal[-1].kind is RecordKind.REJECTION
    assert engine.journal[-1].after.quantity == -4


@pytest.mark.parametrize("policy", list(StopConflictPolicy))
def test_invalid_reversal_attachment_obeys_old_side_conflict(
    policy: StopConflictPolicy,
) -> None:
    """A new-side guard is atomic; STOP_FIRST cancels it with its target."""
    config = EventConfig(
        initial_capital=10000,
        transaction_cost_bps=10,
        stop_conflict_policy=policy,
    )
    engine = EventEngine(config)
    strategy = ScriptedStrategy(
        config,
        (
            StrategyDecision(CashTarget(1000), AbsoluteStop(95)),
            StrategyDecision(CashTarget(-900), AbsoluteStop(85)),
        ),
    )
    data = ohlc([(100,) * 4, (100,) * 4, (90,) * 4])
    if policy is StopConflictPolicy.TARGET_FIRST:
        with pytest.raises(
            ValueError, match="entry absolute stop already triggered"
        ):
            engine.run(strategy, data)
        assert [
            (r.fill.quantity, r.fill.price) for r in engine.journal if r.fill
        ] == [(10, 100)]
        assert engine.journal[-1].after.quantity == 10
        assert engine.journal[-1].after.fees == 1
        assert engine.journal[-1].context_after.active_stop.price == 95
    else:
        portfolio = engine.run(strategy, data)
        assert [
            (r.fill.quantity, r.fill.price) for r in engine.journal if r.fill
        ] == [(10, 100), (-10, 90)]
        assert portfolio.iloc[-1].portfolio_value == pytest.approx(9898.1)
        assert engine.journal[-1].context_after.pending_stop is None
        assert not any(r.kind is RecordKind.REJECTION for r in engine.journal)


@pytest.mark.parametrize(
    "side, extreme", [(1, 95.00000000000001), (-1, 104.99999999999999)]
)
def test_no_trigger_tolerance_at_adjacent_float(
    side: int, extreme: float
) -> None:
    """The float immediately inside a stop stays protected without triggering."""
    bar = (100, 100, extreme, 100) if side == 1 else (100, extreme, 100, 100)
    portfolio, journal, _ = execute(
        [(100,) * 4, bar],
        (StrategyDecision(CashTarget(side * 1000), EntryRelativeStop(0.05)),),
    )
    assert portfolio.iloc[-1].quantity == side * 10
    assert portfolio.iloc[-1].portfolio_value == 10000
    assert len([r for r in journal if r.fill]) == 1


@pytest.mark.parametrize("side, stop, gap", [(1, 95, 90), (-1, 105, 110)])
def test_delayed_absolute_entry_can_start_crossed_without_entry_guard(
    side: int, stop: float, gap: float
) -> None:
    """NEXT_BAR permits a crossed entry; the next available open activates it."""
    portfolio, journal, observations = execute(
        [(100,) * 4, (gap,) * 4, (gap,) * 4],
        (StrategyDecision(CashTarget(side * 10 * gap), AbsoluteStop(stop)),),
        stop_activation_policy=StopActivationPolicy.NEXT_BAR,
    )
    assert portfolio.quantity.tolist() == [0, side * 10, 0]
    assert observations[1][1].context.active_stop is None
    assert observations[1][1].context.scheduled_stop.price == stop
    assert [(r.fill.quantity, r.fill.price) for r in journal if r.fill] == [
        (side * 10, gap),
        (-side * 10, gap),
    ]
    assert portfolio.iloc[-1].portfolio_value == 10000


@pytest.mark.parametrize("side, equity", [(1, 9650), (-1, 9550)])
@pytest.mark.parametrize("rebase", list(StopRebasePolicy))
def test_automatic_reduction_preserves_price_and_protects_remainder(
    side: int, equity: float, rebase: StopRebasePolicy
) -> None:
    """Drift sales reduce 10 to 8 at 125, preserving basis100 and the stop."""
    portfolio, journal, observations = execute(
        [(100,) * 4, (100,) * 4, (125,) * 4, (125, 151, 49, 125)],
        (StrategyDecision(CashTarget(side * 1000), EntryRelativeStop(0.5)),),
        stop_rebase_policy=rebase,
        rebalance_policy=RebalancePolicy.EVERY_BAR,
    )
    price = 50 if side == 1 else 150
    assert observations[2][1].quantity == side * 8
    assert observations[2][1].average_entry == 100
    assert observations[2][1].context.active_stop.price == price
    assert [(r.fill.quantity, r.fill.price) for r in journal if r.fill] == [
        (side * 10, 100),
        (-side * 2, 125),
        (-side * 8, price),
    ]
    assert not any(r.location.reason == "stop rebased" for r in journal)
    assert portfolio.iloc[-1].portfolio_value == equity
