"""Engine-owned averaged net-position accounting and ordered audit records.

These primitives apply explicit fills, not targets. Target sizing, funding,
chronology and protection execution belong to the event loop. No legacy return
allocation, full-frame strategy inheritance or global mutable state is used.
"""

from dataclasses import dataclass
from enum import Enum
from math import isclose, isfinite, ulp
from typing import Optional, Tuple

import pandas as pd

from data_models import Instrument
from event_strategy import (
    EventConfig,
    ExecutionPhase,
    StrategyDecision,
    TradingContext,
    TradingState,
    _finite_real,
)


class RecordKind(Enum):
    """Journal events, including explicit non-fill outcomes."""

    DECISION = "decision"
    FILL = "fill"
    ACTION = "action"
    CANCELLATION = "cancellation"
    REJECTION = "rejection"
    UNFILLED = "unfilled"


@dataclass(frozen=True)
class AccountBalance:
    """Cash and one signed average-entry position, with gross P&L and fees."""

    cash: float
    quantity: float = 0.0
    average_entry: Optional[float] = None
    gross_realized_pnl: float = 0.0
    fees: float = 0.0


@dataclass(frozen=True)
class AuditLocation:
    """Immutable causal context shared by linked reversal portions."""

    timestamp: pd.Timestamp
    phase: ExecutionPhase
    reason: str
    parent_id: Optional[int] = None

    def __post_init__(self) -> None:
        if not isinstance(self.timestamp, pd.Timestamp) or pd.isna(
            self.timestamp
        ):
            raise ValueError("timestamp must be a nonmissing pandas Timestamp")
        if not isinstance(self.phase, ExecutionPhase):
            raise TypeError("phase must be ExecutionPhase")
        if not isinstance(self.reason, str) or not self.reason.strip():
            raise ValueError("reason must be a nonempty string")
        if self.parent_id is not None and (
            type(self.parent_id) is not int or self.parent_id <= 0
        ):
            raise ValueError("parent_id must be a positive integer or None")


@dataclass(frozen=True)
class FillDetails:
    """One portion of a fill; fill_id links portions and fees sum to the cost.

    A reversal has close/open portions sharing fill_id (the first record ID).
    Other fills have a single portion. Quantity is signed and fee nonnegative.
    """

    fill_id: int
    quantity: float
    price: float
    fee: float
    portion: str


@dataclass(frozen=True)
class AuditRecord:
    """An ordered immutable event; record_id is the one-based sequence number."""

    record_id: int
    kind: RecordKind
    location: AuditLocation
    before: AccountBalance
    after: AccountBalance
    context_before: TradingContext
    context_after: TradingContext
    config: EventConfig
    fill: Optional[FillDetails] = None
    decision: Optional[StrategyDecision] = None


def _closing_cash(cash: float, traded_value: float, fee: float) -> float:
    """Settle a flat exit, tolerating only negative cancellation roundoff.

    Four operand ULPs cover the rounded notional/fee and two subtractions.
    Scale by the operands, not the near-zero result, without an absolute floor.
    Positive cash and genuine deficits remain unchanged. Call only for closes;
    neither target notionals nor fees are rounded or resized.
    """
    remaining = cash - traded_value - fee
    if isfinite(remaining) and remaining < 0:
        bound = 4 * max(ulp(cash), ulp(traded_value), ulp(fee))
        if -remaining <= bound:
            return 0.0
    return remaining


def _apply_portion(
    before: AccountBalance, quantity: float, price: float, fee: float
) -> AccountBalance:
    """Apply one opening, addition, reduction or close (never a reversal)."""
    remaining = before.quantity + quantity
    realized = before.gross_realized_pnl
    entry = before.average_entry
    if before.quantity == 0:
        entry = price
    elif (before.quantity > 0) == (quantity > 0):
        weight = abs(quantity) / abs(remaining)
        entry = entry * (1 - weight) + price * weight
    else:
        direction = 1 if before.quantity > 0 else -1
        realized += abs(quantity) * (price - entry) * direction
        if remaining == 0:
            entry = None
    return AccountBalance(
        cash=(
            _closing_cash(before.cash, quantity * price, fee)
            if remaining == 0
            else before.cash - quantity * price - fee
        ),
        quantity=remaining,
        average_entry=entry,
        gross_realized_pnl=realized,
        fees=before.fees + fee,
    )


class FillLedger:
    """Own one account and append-only journal; never pass this to callbacks.

    Mutations validate before committing. Explicit fill prices must be positive
    and all resulting values finite, with nonnegative equity. Funding/target
    bounds are the caller's responsibility; this is not a margin model.
    """

    def __init__(
        self, config: EventConfig, instrument: Optional[Instrument] = None
    ) -> None:
        if not isinstance(config, EventConfig):
            raise TypeError("config must be EventConfig")
        if instrument is not None and not isinstance(instrument, Instrument):
            raise TypeError("instrument must be Instrument or None")
        self._config = config
        self._instrument = instrument
        self._balance = AccountBalance(config.initial_capital)
        self._context = TradingContext()
        self._journal: list[AuditRecord] = []

    @property
    def context(self) -> TradingContext:
        """Current immutable instructions, without copying journal history."""
        return self._context

    @property
    def config(self) -> EventConfig:
        """Frozen settings shared by engine-owned collaborators."""
        return self._config

    @property
    def next_record_id(self) -> int:
        """Next deterministic identity for a context created by record()."""
        return len(self._journal) + 1

    def get_record(self, record_id: int) -> AuditRecord:
        """Look up one existing audit identity without copying the journal."""
        if type(record_id) is not int or not 0 < record_id <= len(
            self._journal
        ):
            raise ValueError("record_id must reference an existing record")
        return self._journal[record_id - 1]

    @property
    def journal(self) -> Tuple[AuditRecord, ...]:
        """Export an immutable journal on demand, never during a snapshot."""
        return tuple(self._journal)

    def _validate_parent(self, parent_id: Optional[int]) -> None:
        if parent_id is not None and not 0 < parent_id <= len(self._journal):
            raise ValueError("parent_id must reference an existing record")

    def _validate_context(self, context: TradingContext) -> None:
        if not isinstance(context, TradingContext):
            raise TypeError("context must be TradingContext")
        for instruction in (context.active_target, context.pending_target):
            if instruction is None:
                continue
            self._validate_parent(instruction.decision_id)
            decision = self._journal[instruction.decision_id - 1].decision
            if decision is None or decision.target != instruction.target:
                raise ValueError("target must match its journal decision")

        for stop in (
            context.pending_stop,
            context.scheduled_stop,
            context.active_stop,
        ):
            if stop is None:
                continue
            decision = self.get_record(stop.decision_id).decision
            if decision is None or decision.stop != stop.specification:
                raise ValueError("stop must match its journal decision")
            if stop.stop_id > self.next_record_id:
                raise ValueError("stop_id must reference its creation record")
            if stop.stop_id < self.next_record_id:
                created = self.get_record(
                    stop.stop_id
                ).context_after.pending_stop
                if created is None or (
                    created.stop_id,
                    created.decision_id,
                    created.specification,
                ) != (stop.stop_id, stop.decision_id, stop.specification):
                    raise ValueError(
                        "stop_id must reference its creation record"
                    )

    def record(
        self,
        kind: RecordKind,
        location: AuditLocation,
        *,
        decision: Optional[StrategyDecision] = None,
        context: Optional[TradingContext] = None,
    ) -> AuditRecord:
        """Append a decision/action/outcome and optionally replace context.

        Args:
            kind: A non-fill event; fills can only be produced by fill().
            location: Bar label, logical phase, reason and optional parent ID.
            decision: Required only for DECISION records.
            context: New instruction/protection context, or retain the current.

        Returns:
            The appended record, with unchanged economic balances.

        Raises:
            ValueError: A link, decision payload or event kind is invalid.
            TypeError: An input does not use the declared immutable type.
        """
        if not isinstance(kind, RecordKind) or kind is RecordKind.FILL:
            raise ValueError("record requires a non-fill RecordKind")
        if not isinstance(location, AuditLocation):
            raise TypeError("location must be AuditLocation")
        self._validate_parent(location.parent_id)
        if kind is RecordKind.DECISION:
            if not isinstance(decision, StrategyDecision):
                raise TypeError("DECISION requires StrategyDecision")
        elif decision is not None:
            raise ValueError("Only DECISION records carry a decision")
        updated_context = self._context if context is None else context
        self._validate_context(updated_context)
        record = AuditRecord(
            len(self._journal) + 1,
            kind,
            location,
            self._balance,
            self._balance,
            self._context,
            updated_context,
            self._config,
            decision=decision,
        )
        self._journal.append(record)
        self._context = updated_context
        return record

    def fill(
        self,
        quantity: float,
        price: float,
        *,
        timestamp: pd.Timestamp,
        phase: ExecutionPhase = ExecutionPhase.OPENING,
        reason: str = "target rebalance",
        parent_id: Optional[int] = None,
    ) -> Tuple[AuditRecord, ...]:
        """Apply a signed fractional delta, debiting proportional fees once.

        Args:
            quantity: Signed change, not a target; exact zero creates no record.
            price: Finite positive fill price in account currency per unit.
            timestamp: Original bar label; no exchange-open time is fabricated.
            phase: Execution phase within that observation.
            reason: Human-readable cause of the fill.
            parent_id: Causal record; defaults to the active target's decision.

        Returns:
            One fill record, or linked close/open records for a reversal.

        Raises:
            ValueError: Invalid scalars, links or resulting accounting. Failures
                leave balances, sequence and journal unchanged.
        """
        quantity = _finite_real(quantity, "quantity")
        price = _finite_real(price, "price")
        if price <= 0:
            raise ValueError("price must be positive")
        if parent_id is None and self._context.active_target is not None:
            parent_id = self._context.active_target.decision_id
        location = AuditLocation(timestamp, phase, reason, parent_id)
        self._validate_parent(parent_id)
        if quantity == 0:
            return ()
        fee = (
            abs(quantity) * price * (self._config.transaction_cost_bps / 10000)
        )
        if not isfinite(fee):
            raise ValueError("fill fee must remain finite")
        old_quantity = self._balance.quantity
        opposite = old_quantity != 0 and (old_quantity > 0) != (quantity > 0)
        if opposite and abs(quantity) > abs(old_quantity):
            closing_fee = fee * (abs(old_quantity) / abs(quantity))
            portions = (
                (-old_quantity, closing_fee, "close"),
                (quantity + old_quantity, fee - closing_fee, "open"),
            )
        else:
            label = "increase" if old_quantity else "open"
            if opposite:
                label = (
                    "close" if abs(quantity) == abs(old_quantity) else "reduce"
                )
            portions = ((quantity, fee, label),)
        fill_id = len(self._journal) + 1
        records = []
        before = self._balance
        for delta, portion_fee, label in portions:
            after = _apply_portion(before, delta, price, portion_fee)
            records.append(
                AuditRecord(
                    fill_id + len(records),
                    RecordKind.FILL,
                    location,
                    before,
                    after,
                    self._context,
                    self._context,
                    self._config,
                    FillDetails(fill_id, delta, price, portion_fee, label),
                )
            )
            before = after
        self._snapshot(before, timestamp, price)
        self._journal.extend(records)
        self._balance = before
        return tuple(records)

    def snapshot(self, timestamp: pd.Timestamp, price: float) -> TradingState:
        """Return a marked immutable account; do not mutate or copy history."""
        price = _finite_real(price, "price")
        if price <= 0:
            raise ValueError("price must be positive")
        return self._snapshot(self._balance, timestamp, price)

    def _snapshot(
        self, balance: AccountBalance, timestamp: pd.Timestamp, price: float
    ) -> TradingState:
        value = balance.quantity * price
        equity = balance.cash + value
        unrealized = (
            balance.quantity * (price - balance.average_entry)
            if balance.average_entry is not None
            else 0.0
        )
        reconciled = (
            self._config.initial_capital
            + balance.gross_realized_pnl
            + unrealized
            - balance.fees
        )
        if not isfinite(equity) or equity < 0:
            raise ValueError("equity must remain finite and nonnegative")
        if equity == 0 and balance.quantity != 0:
            raise ValueError("nonflat holdings require positive equity")
        if not isclose(equity, reconciled, rel_tol=1e-9, abs_tol=1e-8):
            raise ValueError(
                "cash/holdings and P&L accounting do not reconcile"
            )
        return TradingState(
            timestamp,
            self._instrument,
            balance.cash,
            equity,
            balance.quantity,
            value,
            value / equity if equity else 0.0,
            balance.average_entry,
            balance.gross_realized_pnl,
            unrealized,
            balance.fees,
            self._config.rebalance_policy,
            self._config.stop_conflict_policy,
            self._context,
        )
