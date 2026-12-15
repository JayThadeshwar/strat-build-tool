"""Engine-owned stop scheduling; no trigger pricing or order execution.

All state lives in FillLedger's immutable context and append-only journal.
The event loop must call at_open before fills, validate_entry before a new-side
fill, and after_fill once with all portions of each committed fill. This
collaborator never sizes targets, places fills or inspects intrabar ranges.
"""

from dataclasses import replace
from typing import Optional, Tuple, Union

import pandas as pd

from event_strategy import (
    AbsoluteStop,
    CancelStop,
    CashTarget,
    EntryRelativeStop,
    StopActivationPolicy,
    StopRebasePolicy,
    StopSnapshot,
    StopStatus,
    TradingContext,
    TradingState,
    _finite_real,
)
from trading_ledger import (
    AuditLocation,
    AuditRecord,
    ExecutionPhase,
    FillLedger,
    RecordKind,
)


def _side(quantity: float) -> int:
    """Return the exact net side, without treating small holdings as flat."""
    return (quantity > 0) - (quantity < 0)


def _resolve(
    specification: Union[AbsoluteStop, EntryRelativeStop],
    average_entry: float,
    side: int,
) -> float:
    """Resolve from the ledger basis and reuse price validation for overflow."""
    if isinstance(specification, AbsoluteStop):
        return specification.price
    return AbsoluteStop(
        average_entry * (1 - side * specification.distance)
    ).price


class StopLifecycle:
    """Transition protection through the existing ledger's immutable context.

    This is an internal engine collaborator, never a callback argument. Its
    submission/entry validators journal rejected intent before raising.
    """

    def __init__(self, ledger: FillLedger) -> None:
        if not isinstance(ledger, FillLedger):
            raise TypeError("ledger must be FillLedger")
        self._ledger = ledger

    def _record(
        self,
        location: AuditLocation,
        context: Optional[TradingContext] = None,
        kind: RecordKind = RecordKind.ACTION,
    ) -> None:
        self._ledger.record(kind, location, context=context)

    def _reject(self, location: AuditLocation) -> None:
        self._record(location, kind=RecordKind.REJECTION)
        raise ValueError(location.reason)

    def submit(
        self, state: TradingState, decision_id: int, *, close_price: float
    ) -> None:
        """Queue a recorded close stop action, retaining existing protection.

        Args:
            state: Current close-marked account, used to validate replacements.
            decision_id: Existing DECISION record for this completed bar.
            close_price: Exact observed close, not reconstructed marked value.

        Raises:
            ValueError: Invalid link, flat creation, or crossed replacement.
        """
        close_price = AbsoluteStop(close_price).price
        record = self._ledger.get_record(decision_id)
        if (
            record.decision is None
            or record.location.timestamp != state.timestamp
        ):
            raise ValueError("stop submission requires this bar's decision")
        decision = record.decision
        command = decision.stop
        if command is None:
            return
        side = _side(state.quantity)
        target = decision.target
        if (
            target is None
            and side == 0
            and state.context.pending_target is not None
        ):
            target = state.context.pending_target.target
        if target is not None:
            value = (
                target.amount
                if isinstance(target, CashTarget)
                else target.fraction
            )
            side = _side(value)
        price = None
        if not isinstance(command, CancelStop):
            reason = None
            if side == 0:
                reason = "cannot create stop while flat without an entry target"
            elif side == _side(state.quantity):
                price = _resolve(command, state.average_entry, side)
                if side * (price - close_price) > 0:
                    reason = "replacement is beyond the completed close"
            if reason:
                self._reject(
                    AuditLocation(
                        state.timestamp,
                        ExecutionPhase.CLOSE,
                        reason,
                        decision_id,
                    )
                )
        context = self._ledger.context
        if context.pending_stop is not None:
            self._record(
                AuditLocation(
                    state.timestamp,
                    ExecutionPhase.CLOSE,
                    "pending stop superseded",
                    decision_id,
                ),
                replace(context, pending_stop=None),
                RecordKind.CANCELLATION,
            )
        pending = StopSnapshot(
            self._ledger.next_record_id,
            decision_id,
            command,
            price,
            side,
            StopStatus.SUBMITTED,
            state.timestamp,
        )
        self._record(
            AuditLocation(
                state.timestamp,
                ExecutionPhase.CLOSE,
                "stop created",
                decision_id,
            ),
            replace(self._ledger.context, pending_stop=pending),
        )

    def _activate(self, stop: StopSnapshot, timestamp: pd.Timestamp) -> None:
        context = self._ledger.context
        active = replace(stop, status=StopStatus.ACTIVE)
        resolved = replace(
            context, active_stop=active, scheduled_stop=None, pending_stop=None
        )
        if (
            context.active_stop is not None
            or context.scheduled_stop is not None
        ):
            self._record(
                AuditLocation(
                    timestamp,
                    ExecutionPhase.OPENING,
                    "stop replaced",
                    stop.decision_id,
                ),
                resolved,
            )
        self._record(
            AuditLocation(
                timestamp,
                ExecutionPhase.OPENING,
                "stop activated",
                stop.decision_id,
            ),
            resolved,
        )

    def at_open(self, state: TradingState) -> None:
        """Apply close updates before conflicts; never revalidate a gap.

        Attachments to a flat entry or reversal wait for their actual fill.
        Existing-position replacements activate here under either policy.
        """
        pending = self._ledger.context.pending_stop
        if pending is not None and state.timestamp > pending.submitted_at:
            if isinstance(pending.specification, CancelStop):
                self.cancel(state.timestamp, parent_id=pending.decision_id)
            elif pending.price is not None and pending.side == _side(
                state.quantity
            ):
                self._activate(pending, state.timestamp)
        context = self._ledger.context
        scheduled = context.scheduled_stop
        if (
            scheduled is not None
            and state.timestamp > scheduled.activation_after
        ):
            # Activation preserves a possible new-side attachment waiting for
            # its reversal fill later in this same opening.
            self._record(
                AuditLocation(
                    state.timestamp,
                    ExecutionPhase.OPENING,
                    "stop activated",
                    scheduled.decision_id,
                ),
                replace(
                    context,
                    scheduled_stop=None,
                    active_stop=replace(scheduled, status=StopStatus.ACTIVE),
                ),
            )

    def cancel(
        self,
        timestamp: pd.Timestamp,
        *,
        parent_id: Optional[int] = None,
        phase: ExecutionPhase = ExecutionPhase.OPENING,
    ) -> None:
        """Cancel all protection, including attachments; absent is an audited no-op.

        The execution owner can use this on a protection exit that also cancels
        pending targets. This method does not itself modify any target.
        """
        context = self._ledger.context
        present = context.active_stop or context.scheduled_stop
        reason = (
            "stop cancelled"
            if present
            else "stop cancellation: protection absent"
        )
        self._record(
            AuditLocation(timestamp, phase, reason, parent_id),
            replace(
                context,
                active_stop=None,
                scheduled_stop=None,
                pending_stop=None,
            ),
            RecordKind.CANCELLATION,
        )

    def after_fill(self, records: Tuple[AuditRecord, ...]) -> None:
        """Resolve new-side attachments, invalidate closes, and rebase additions.

        Args:
            records: Complete portions returned by one successful ledger.fill.
                An empty tuple is a no-op; accounting stays owned by the ledger.
        """
        if not records:
            return
        first, last = records[0], records[-1]
        if any(
            record.fill is None
            or self._ledger.get_record(record.record_id) != record
            for record in records
        ):
            raise ValueError("after_fill requires committed fill records")
        before, after = first.before, last.after
        timestamp = last.location.timestamp
        side = _side(after.quantity)
        context = self._ledger.context
        stop = context.active_stop or context.scheduled_stop
        if stop is not None and side != stop.side:
            self._record(
                AuditLocation(
                    timestamp,
                    last.location.phase,
                    "closed or reversed: stop cancelled",
                    last.record_id,
                ),
                replace(context, active_stop=None, scheduled_stop=None),
                RecordKind.CANCELLATION,
            )
        pending = self._ledger.context.pending_stop
        if (
            pending is not None
            and pending.side == _side(before.quantity)
            and pending.side != 0
            and side != pending.side
        ):
            self._record(
                AuditLocation(
                    timestamp,
                    last.location.phase,
                    "closed or reversed: pending stop cancelled",
                    last.record_id,
                ),
                replace(self._ledger.context, pending_stop=None),
                RecordKind.CANCELLATION,
            )
            pending = None
        if (
            pending is not None
            and not isinstance(pending.specification, CancelStop)
            and pending.price is None
            and side == pending.side
            and side != _side(before.quantity)
            and timestamp > pending.submitted_at
        ):
            self._attach(pending, after.average_entry, timestamp)
        elif side == _side(before.quantity) and abs(after.quantity) > abs(
            before.quantity
        ):
            self._rebase(after.average_entry, last)

    def _attach(
        self, pending: StopSnapshot, entry: float, timestamp: pd.Timestamp
    ) -> None:
        price = _resolve(pending.specification, entry, pending.side)
        stop = replace(pending, price=price)
        if (
            self._ledger.config.stop_activation_policy
            is StopActivationPolicy.AFTER_FILL
        ):
            self._activate(stop, timestamp)
        else:
            scheduled = replace(
                stop, status=StopStatus.SCHEDULED, activation_after=timestamp
            )
            self._record(
                AuditLocation(
                    timestamp,
                    ExecutionPhase.OPENING,
                    "stop scheduled",
                    stop.decision_id,
                ),
                replace(
                    self._ledger.context,
                    pending_stop=None,
                    scheduled_stop=scheduled,
                ),
            )

    def _rebase(self, entry: float, fill: AuditRecord) -> None:
        context = self._ledger.context
        stop = context.active_stop or context.scheduled_stop
        if (
            stop is None
            or not isinstance(stop.specification, EntryRelativeStop)
            or self._ledger.config.stop_rebase_policy
            is StopRebasePolicy.KEEP_PRICE
        ):
            return
        updated = replace(
            stop, price=_resolve(stop.specification, entry, stop.side)
        )
        field = (
            "active_stop"
            if stop.status is StopStatus.ACTIVE
            else "scheduled_stop"
        )
        self._record(
            AuditLocation(
                fill.location.timestamp,
                fill.location.phase,
                "stop rebased",
                fill.record_id,
            ),
            replace(context, **{field: updated}),
        )

    def validate_entry(
        self, state: TradingState, quantity: float, price: float
    ) -> None:
        """Reject crossed immediate absolute entry protection before any fill.

        quantity is the proposed signed fill delta. Existing-position replacement
        gaps are deliberately excluded; native triggering belongs to execution.
        """
        quantity = _finite_real(quantity, "quantity")
        price = AbsoluteStop(price).price
        pending = self._ledger.context.pending_stop
        side = _side(state.quantity + quantity)
        if (
            pending is not None
            and isinstance(pending.specification, AbsoluteStop)
            and self._ledger.config.stop_activation_policy
            is StopActivationPolicy.AFTER_FILL
            and side != 0
            and side != _side(state.quantity)
            and side == pending.side
            and side * (price - pending.specification.price) <= 0
        ):
            self._reject(
                AuditLocation(
                    state.timestamp,
                    ExecutionPhase.OPENING,
                    "entry absolute stop already triggered",
                    pending.decision_id,
                )
            )
