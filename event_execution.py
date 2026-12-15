"""Next-open event orchestration; accounting belongs to the fill ledger."""

from dataclasses import replace
from math import isclose, isfinite
from typing import Optional, Tuple, Union

import pandas as pd

from base_strategy import iter_bars
from data_models import DataMetadata, Instrument, OHLCVBar
from event_strategy import (
    CashTarget,
    EventConfig,
    EventDrivenStrategy,
    ExposureTarget,
    RebalancePolicy,
    StopActivationPolicy,
    StopConflictPolicy,
    StrategyDecision,
    TargetInstruction,
    TradingContext,
    TradingState,
)
from metric_math import resolve_annualization, validate_portfolio
from stop_lifecycle import StopLifecycle
from trading_ledger import (
    AuditLocation,
    AuditRecord,
    ExecutionPhase,
    FillLedger,
    RecordKind,
    _closing_cash,
)


def _target_delta(
    state: TradingState,
    target: Union[ExposureTarget, CashTarget],
    price: float,
    fee_rate: float,
) -> float:
    """Solve a total target against post-fee equity, without allocating returns.

    For signed notional change d, fraction f and old notional v:
    d = (f * equity - v) / (1 + f * fee_rate * sign(d)).
    Enumerating the two signs also handles unusually large fee rates explicitly.
    Select the feasible solution with least turnover, including exact no-ops.
    """
    value = target.amount if isinstance(target, CashTarget) else target.fraction
    if state.equity == 0:
        if value != 0:
            raise ValueError("Cannot open exposure at zero equity")
        return 0.0
    if value == 0:
        # Negate units directly and use the ledger's flat-exit settlement bound.
        delta = -state.quantity
        available = _closing_cash(
            state.cash, delta * price, abs(delta) * price * fee_rate
        )
        if not isfinite(available) or available < 0:
            raise ValueError("Flat target cannot fit post-fee equity")
        return delta
    if isinstance(target, CashTarget):
        quantity = target.amount / price
        delta = quantity - state.quantity
        available = state.equity - abs(delta) * price * fee_rate
        # Match the exposure funding bound without resizing the cash target.
        if not isfinite(available) or (
            abs(target.amount) > available
            and not isclose(
                abs(target.amount), available, rel_tol=1e-12, abs_tol=0
            )
        ):
            raise ValueError("Cash target exceeds post-fee equity")
        return delta
    difference = target.fraction * state.equity - state.marked_value
    if difference == 0:
        return 0.0
    candidates = []
    for sign in (-1, 1):
        divisor = 1 + target.fraction * fee_rate * sign
        if divisor == 0:
            continue
        delta = difference / divisor / price
        if delta * sign <= 0 or not isfinite(delta):
            continue
        notional = (state.quantity + delta) * price
        available = state.equity - abs(delta) * price * fee_rate
        if (
            isfinite(available)
            and available > 0
            and (
                abs(notional) <= available
                or isclose(abs(notional), available, rel_tol=1e-12, abs_tol=0)
            )
        ) or (available == 0 and notional == 0):
            candidates.append(delta)
    if not candidates:
        raise ValueError("Exposure target cannot fit post-fee equity")
    return min(candidates, key=abs)


class _ProtectionHooks:
    """Native trigger pricing over immutable state; retain the fake-test seam."""

    def at_open(self, state: TradingState, price: float) -> bool:
        """Request an opening exit using opening information only."""
        stop = state.context.active_stop
        return stop is not None and stop.side * (price - stop.price) <= 0

    def within_bar(self, state: TradingState, bar: OHLCVBar) -> Optional[float]:
        """Price an exact touch at the stop, after opening gap checks."""
        stop = state.context.active_stop
        if stop is None:
            return None
        extreme = bar.low if stop.side == 1 else bar.high
        return stop.price if stop.side * (extreme - stop.price) <= 0 else None

    def invalidate(self) -> None:
        """Lifecycle owns native invalidation; fake collaborators may override."""


def _validate_protected_bar(bar: OHLCVBar) -> None:
    """Require a complete consistent range only when native protection uses it.

    Lazy bar conversion already validates scalar types and the close. Keep
    range relationships here, outside the unprotected/vectorized contract.
    """
    prices = (bar.open, bar.high, bar.low, bar.close)
    if any(p is None or not isfinite(p) or p <= 0 for p in prices) or not (
        bar.low
        <= min(bar.open, bar.close)
        <= max(bar.open, bar.close)
        <= bar.high
    ):
        raise ValueError(
            "Native protected bar requires consistent positive OHLC"
        )


class EventEngine:
    """Own data, ledger and scheduling without delivering them to callbacks.

    This low-level engine consumes normalized frames, including short test
    frames. Backtester retains the shared loader's 200-row minimum.
    Native fixed stops protect net holdings; no slippage, borrowing or terminal
    liquidation is provided.
    """

    def __init__(
        self,
        config: EventConfig,
        instrument: Optional[Instrument] = None,
        metadata: Optional[DataMetadata] = None,
    ) -> None:
        self._config = config
        self._ledger = FillLedger(config, instrument)
        self._stops = StopLifecycle(self._ledger)
        self._metadata = metadata if metadata is not None else DataMetadata()
        self._protection = _ProtectionHooks()
        self._started = False
        self._last_rebalance = None

    @property
    def journal(self) -> Tuple[AuditRecord, ...]:
        """Return immutable audit records, also available after a failed run."""
        return self._ledger.journal

    def _record(
        self,
        state: TradingState,
        phase: ExecutionPhase,
        reason: str,
        *,
        kind: RecordKind = RecordKind.ACTION,
        context: Optional[TradingContext] = None,
        parent_id: Optional[int] = None,
    ) -> None:
        self._ledger.record(
            kind,
            AuditLocation(state.timestamp, phase, reason, parent_id),
            context=context,
        )

    def _invalidate(self, state: TradingState, phase: ExecutionPhase) -> None:
        self._protection.invalidate()
        self._record(
            state,
            phase,
            "closed or reversed: invalidate old-side protection",
            context=replace(state.context, protection_ids=()),
        )

    def _exit(
        self, state: TradingState, price: float, phase: ExecutionPhase
    ) -> None:
        stop = state.context.active_stop
        trigger_id = None
        if stop is not None:
            trigger = self._ledger.record(
                RecordKind.ACTION,
                AuditLocation(
                    state.timestamp, phase, "stop triggered", stop.stop_id
                ),
            )
            trigger_id = trigger.record_id
        try:
            records = self._ledger.fill(
                -state.quantity,
                price,
                timestamp=state.timestamp,
                phase=phase,
                reason="protection exit",
                parent_id=trigger_id,
            )
        except Exception as error:
            if stop is not None:
                # The triggered stop owns this failed exit, even when a
                # pending reversal carries different new-side protection.
                self._record(
                    state,
                    phase,
                    str(error) or type(error).__name__,
                    kind=RecordKind.REJECTION,
                    parent_id=stop.decision_id,
                )
            raise
        self._stops.after_fill(records)
        if stop is not None or self._ledger.context.pending_stop is not None:
            self._stops.cancel(
                state.timestamp, phase=phase, parent_id=trigger_id
            )
        self._invalidate(self._ledger.snapshot(state.timestamp, price), phase)
        self._record(
            state,
            phase,
            "protection exit cancels active and pending targets",
            kind=RecordKind.CANCELLATION,
            context=TradingContext(),
        )

    def _rebalance(self, state: TradingState, price: float) -> None:
        context = state.context
        instruction = context.pending_target or context.active_target
        if instruction is None or (
            context.pending_target is None
            and self._config.rebalance_policy is RebalancePolicy.ON_DECISION
        ):
            return
        if context.pending_target is not None:
            if context.active_target is not None:
                self._record(
                    state,
                    ExecutionPhase.OPENING,
                    "explicit decision replaces active target",
                    kind=RecordKind.CANCELLATION,
                    parent_id=context.active_target.decision_id,
                )
            self._record(
                state,
                ExecutionPhase.OPENING,
                "activate pending target",
                context=replace(
                    context, active_target=instruction, pending_target=None
                ),
                parent_id=instruction.decision_id,
            )
        # An unchanged target, price and account is an exact economic no-op.
        # Remember the achieved account rather than rounding small real trades
        # away or resolving the fee equation against its own floating residue.
        key = (instruction.target, price, state.quantity, state.cash)
        try:
            delta = (
                0.0
                if key == self._last_rebalance
                else _target_delta(
                    state,
                    instruction.target,
                    price,
                    self._config.transaction_cost_bps / 10000,
                )
            )
            self._stops.validate_entry(state, delta, price)
            records = self._ledger.fill(delta, price, timestamp=state.timestamp)
        except Exception as error:
            # Entry guards already identify their stop decision. Other sizing
            # or fill failures belong to this target, even with an active stop.
            if self.journal[-1].kind is not RecordKind.REJECTION:
                self._record(
                    state,
                    ExecutionPhase.OPENING,
                    str(error) or type(error).__name__,
                    kind=RecordKind.REJECTION,
                    parent_id=instruction.decision_id,
                )
            raise
        self._stops.after_fill(records)
        after = self._ledger.snapshot(state.timestamp, price)
        self._last_rebalance = (
            instruction.target,
            price,
            after.quantity,
            after.cash,
        )
        if state.quantity != 0 and state.quantity * after.quantity <= 0:
            self._invalidate(after, ExecutionPhase.OPENING)

    def _opening(self, bar: OHLCVBar) -> None:
        state = self._ledger.snapshot(bar.timestamp, bar.open)
        self._stops.at_open(state)
        state = self._ledger.snapshot(bar.timestamp, bar.open)
        if state.context.active_stop is not None or (
            state.context.pending_stop is not None
            and self._config.stop_activation_policy
            is StopActivationPolicy.AFTER_FILL
        ):
            _validate_protected_bar(bar)
        policy = self._config.stop_conflict_policy
        self._record(
            state, ExecutionPhase.OPENING, f"opening policy: {policy.value}"
        )
        if policy is StopConflictPolicy.STOP_FIRST:
            if state.quantity and self._protection.at_open(state, bar.open):
                self._exit(state, bar.open, ExecutionPhase.OPENING)
                return
            self._rebalance(state, bar.open)
            state = self._ledger.snapshot(bar.timestamp, bar.open)
            # A rebase/new attachment can cross the open after its fill. It
            # must exit here, not at a fictitious favorable intrabar price.
            if (
                state.context.active_stop is not None
                and self._protection.at_open(state, bar.open)
            ):
                self._exit(state, bar.open, ExecutionPhase.OPENING)
        else:
            self._rebalance(state, bar.open)
            state = self._ledger.snapshot(bar.timestamp, bar.open)
            if state.quantity and self._protection.at_open(state, bar.open):
                self._exit(state, bar.open, ExecutionPhase.OPENING)

    def _queue(
        self,
        state: TradingState,
        decision: Optional[StrategyDecision],
        close_price: float,
    ) -> None:
        if decision is None:
            return
        if not isinstance(decision, StrategyDecision):
            raise TypeError("on_bar must return StrategyDecision or None")
        record = self._ledger.record(
            RecordKind.DECISION,
            AuditLocation(
                state.timestamp, ExecutionPhase.CLOSE, "completed-bar decision"
            ),
            decision=decision,
        )
        self._stops.submit(state, record.record_id, close_price=close_price)
        if decision.target is None:
            return
        self._record(
            state,
            ExecutionPhase.CLOSE,
            "queue target for next open",
            context=replace(
                self._ledger.context,
                pending_target=TargetInstruction(
                    record.record_id, decision.target
                ),
            ),
            parent_id=record.record_id,
        )

    def run(
        self, strategy: EventDrivenStrategy, data: pd.DataFrame
    ) -> pd.DataFrame:
        """Execute once, returning close-marked equity and actual exposures.

        Args:
            strategy: Callback-only strategy; receives delivered bars/state.
            data: Owned normalized data with unique increasing datetime index
                and finite positive open/close. No optional OHL is synthesized.

        Returns:
            Portfolio with actual returns, quantity, cash, fees and exposure.
            Analysis and engine policies are recorded in DataFrame attrs.

        Raises:
            ValueError: Invalid event data, funding, accounting, or reuse.
            TypeError: Wrong strategy or callback return contract.
        """
        if self._started:
            raise ValueError("EventEngine executes only one run")
        self._started = True
        if not isinstance(strategy, EventDrivenStrategy):
            raise TypeError("EventEngine requires EventDrivenStrategy")
        owned = data.copy(deep=True)
        if (
            owned.empty
            or not isinstance(owned.index, pd.DatetimeIndex)
            or owned.index.hasnans
            or not owned.index.is_unique
            or not owned.index.is_monotonic_increasing
        ):
            raise ValueError(
                "Event timestamps must be nonempty, unique "
                "and strictly increasing"
            )
        settings = resolve_annualization(
            self._config.periods_per_year, interval=self._metadata.interval
        )
        rows = []
        previous_equity = self._config.initial_capital
        bars = iter_bars(owned)
        for timestamp in owned.index:
            phase = ExecutionPhase.OPENING
            try:
                bar = next(bars)
                if bar.open is None or not isfinite(bar.open) or bar.open <= 0:
                    raise ValueError("Event open must be finite and positive")
                self._opening(bar)
                phase = ExecutionPhase.INTRABAR
                state = self._ledger.snapshot(bar.timestamp, bar.open)
                if state.quantity:
                    exit_price = self._protection.within_bar(state, bar)
                    if exit_price is not None:
                        self._exit(state, exit_price, phase)
                phase = ExecutionPhase.CLOSE
                state = self._ledger.snapshot(bar.timestamp, bar.close)
                actual_return = (
                    state.equity / previous_equity - 1
                    if previous_equity
                    else 0.0
                )
                rows.append(
                    {
                        "portfolio_value": state.equity,
                        "strategy_returns": actual_return,
                        "position": state.actual_exposure,
                        "quantity": state.quantity,
                        "cash": state.cash,
                        "fees": state.fees,
                    }
                )
                previous_equity = state.equity
                self._queue(state, strategy.on_bar(bar, state), bar.close)
            except Exception as error:
                records = self.journal
                if (
                    records
                    and records[-1].kind is RecordKind.REJECTION
                    and records[-1].location.timestamp == timestamp
                    and records[-1].location.phase is phase
                ):
                    # Operation guards already recorded the precise origin.
                    # Do not replace it using unrelated instruction context.
                    raise
                context = (
                    records[-1].context_after if records else TradingContext()
                )
                instruction = context.pending_target or context.active_target
                parent_id = instruction.decision_id if instruction else None
                stop = context.pending_stop or context.active_stop
                if stop is not None:
                    parent_id = stop.decision_id
                if (
                    records
                    and records[-1].kind is RecordKind.DECISION
                    and records[-1].location.timestamp == timestamp
                ):
                    parent_id = records[-1].record_id
                self._ledger.record(
                    RecordKind.REJECTION,
                    AuditLocation(
                        timestamp,
                        phase,
                        str(error) or type(error).__name__,
                        parent_id,
                    ),
                )
                raise
        state = self._ledger.snapshot(bar.timestamp, bar.close)
        if state.context.pending_target is not None:
            self._record(
                state,
                ExecutionPhase.FINAL,
                "no next open: final decision unfilled",
                kind=RecordKind.UNFILLED,
                parent_id=state.context.pending_target.decision_id,
            )
        for stop in (state.context.pending_stop, state.context.scheduled_stop):
            if stop is not None:
                self._record(
                    state,
                    ExecutionPhase.FINAL,
                    "no next open: final stop action unexecuted",
                    kind=RecordKind.UNFILLED,
                    parent_id=stop.decision_id,
                )
        portfolio = pd.DataFrame(rows, index=owned.index)
        portfolio.attrs.update(
            execution_mode="on_bar",
            rebalance_policy=self._config.rebalance_policy.value,
            stop_conflict_policy=self._config.stop_conflict_policy.value,
            stop_activation_policy=self._config.stop_activation_policy.value,
            stop_rebase_policy=self._config.stop_rebase_policy.value,
            analysis_settings=settings,
        )
        validate_portfolio(portfolio, self._config.initial_capital)
        return portfolio
