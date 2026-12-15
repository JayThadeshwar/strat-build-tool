"""Independent immutable contracts for completed-bar event strategies."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from math import isfinite
from numbers import Real
from typing import Optional, Tuple, Union

import pandas as pd

from base_strategy import TradingConfig
from data_models import Instrument, OHLCVBar


class ExecutionMode(Enum):
    """Explicit execution route, never inferred from strategy methods."""

    VECTORIZED = "vectorized"
    ON_BAR = "on_bar"


class RebalancePolicy(Enum):
    """Opening eligibility: every bar, or only after an explicit decision.

    ON_DECISION includes repeated targets; None never cancels an active target.
    Both policies leave the account flat until its first target instruction.
    """

    EVERY_BAR = "every_bar"
    ON_DECISION = "on_decision"


class StopConflictPolicy(Enum):
    """Opening protection/target ordering, never based on future intrabar data.

    These selections order internal protection hooks. Native execution remains
    unavailable until the lifecycle is integrated with the event loop.
    """

    STOP_FIRST = "stop_first"
    TARGET_FIRST = "target_first"


def _finite_real(value: float, name: str) -> float:
    """Normalize signed scalars without accepting booleans or containers."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real scalar")
    try:
        result = float(value)
    except (ValueError, OverflowError) as error:
        raise ValueError(f"{name} must be a finite real scalar") from error
    if not isfinite(result):
        raise ValueError(f"{name} must be a finite real scalar")
    return result


@dataclass(frozen=True)
class ExposureTarget:
    """Total signed desired equity fraction in [-1, 1], not a trade delta.

    Negative means short and zero means flat. Event execution sizes against
    post-fee equity; legacy stake and exposure_mode do not rescale this value.
    """

    fraction: float

    def __post_init__(self) -> None:
        fraction = _finite_real(self.fraction, "fraction")
        if not -1 <= self.fraction <= 1:
            raise ValueError("fraction must be in [-1, 1]")
        object.__setattr__(self, "fraction", fraction)


@dataclass(frozen=True)
class CashTarget:
    """Total signed desired account-currency notional, not an incremental buy.

    Negative means short and zero means flat. Funding depends on the account
    at execution and is deliberately not checked by this immutable value.
    """

    amount: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "amount", _finite_real(self.amount, "amount"))


class StopActivationPolicy(Enum):
    """When an attached new-entry stop first becomes eligible."""

    AFTER_FILL = "after_fill"
    NEXT_BAR = "next_bar"


class StopRebasePolicy(Enum):
    """Whether same-side additions reprice entry-relative protection."""

    KEEP_PRICE = "keep_price"
    RECALCULATE_ON_ADDITION = "recalculate_on_addition"


class ExecutionPhase(Enum):
    """Logical phase at an observation label, not an invented open timestamp."""

    OPENING = "opening"
    INTRABAR = "intrabar"
    CLOSE = "close"
    FINAL = "final"


class StopStatus(Enum):
    """Submitted commands and resolved inactive/active protection."""

    SUBMITTED = "submitted"
    SCHEDULED = "scheduled"
    ACTIVE = "active"


@dataclass(frozen=True)
class AbsoluteStop:
    """A fixed positive account-currency price, independent of entry basis."""

    price: float

    def __post_init__(self) -> None:
        price = _finite_real(self.price, "price")
        if price <= 0:
            raise ValueError("stop price must be positive")
        object.__setattr__(self, "price", price)


@dataclass(frozen=True)
class EntryRelativeStop:
    """Fractional distance from actual average entry; 0.05 means five percent."""

    distance: float

    def __post_init__(self) -> None:
        distance = _finite_real(self.distance, "distance")
        if not 0 < distance < 1:
            raise ValueError(
                "stop distance must be strictly between zero and one"
            )
        object.__setattr__(self, "distance", distance)


@dataclass(frozen=True)
class CancelStop:
    """Explicit cancellation; omission/None instead retains protection."""


@dataclass(frozen=True)
class StrategyDecision:
    """Next-open target, stop command, or both; None retains instructions.

    A stop-only decision never resubmits the active target. A zero target closes
    holdings and cancels protection. New protection plus a zero target conflicts.
    """

    target: Optional[Union[ExposureTarget, CashTarget]] = None
    stop: Optional[Union[AbsoluteStop, EntryRelativeStop, CancelStop]] = None

    def __post_init__(self) -> None:
        if self.target is not None and not isinstance(
            self.target, (ExposureTarget, CashTarget)
        ):
            raise TypeError("target must be ExposureTarget or CashTarget")
        if self.stop is not None and not isinstance(
            self.stop, (AbsoluteStop, EntryRelativeStop, CancelStop)
        ):
            raise TypeError(
                "stop must be AbsoluteStop, EntryRelativeStop or CancelStop"
            )
        if self.target is None and self.stop is None:
            raise TypeError("a target or stop command is required")
        if self.target is not None and isinstance(
            self.stop, (AbsoluteStop, EntryRelativeStop)
        ):
            value = (
                self.target.amount
                if isinstance(self.target, CashTarget)
                else self.target.fraction
            )
            if value == 0:
                raise ValueError("zero target cannot carry new protection")


@dataclass(frozen=True)
class StopSnapshot:
    """Immutable net-position protection; no accounting is duplicated here.

    stop_id is the creation record ID, decision_id the originating decision.
    Submitted commands may have no price yet; scheduled/active stops always do.
    activation_after labels the entry bar for NEXT_BAR scheduling, not a guessed
    future session. activation_phase locates activation within the eventual bar.
    """

    stop_id: int
    decision_id: int
    specification: Union[AbsoluteStop, EntryRelativeStop, CancelStop]
    price: Optional[float]
    side: int
    status: StopStatus
    submitted_at: pd.Timestamp
    activation_phase: ExecutionPhase = ExecutionPhase.OPENING
    activation_after: Optional[pd.Timestamp] = None

    def __post_init__(self) -> None:
        for name in ("stop_id", "decision_id"):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if not isinstance(
            self.specification, (AbsoluteStop, EntryRelativeStop, CancelStop)
        ):
            raise TypeError("specification must be a typed stop command")
        if type(self.side) is not int or self.side not in (-1, 0, 1):
            raise ValueError("side must be -1, 0 or 1")
        if not isinstance(self.status, StopStatus):
            raise TypeError("status must be StopStatus")
        if not isinstance(self.activation_phase, ExecutionPhase):
            raise TypeError("activation_phase must be ExecutionPhase")
        timestamps = [self.submitted_at]
        if self.activation_after is not None:
            timestamps.append(self.activation_after)
        for timestamp in timestamps:
            if not isinstance(timestamp, pd.Timestamp) or pd.isna(timestamp):
                raise ValueError(
                    "stop timestamps must be nonmissing pandas Timestamps"
                )
        if self.price is not None:
            object.__setattr__(self, "price", AbsoluteStop(self.price).price)
        if self.status is not StopStatus.SUBMITTED and (
            self.price is None
            or self.side == 0
            or isinstance(self.specification, CancelStop)
        ):
            raise ValueError(
                "resolved protection requires price, side and stop specification"
            )
        if (
            self.status is StopStatus.SCHEDULED
            and self.activation_after is None
        ):
            raise ValueError("scheduled protection requires activation_after")


@dataclass(frozen=True)
class EventConfig:
    """Frozen event settings independent of legacy stake and exposure mode.

    Common capital, fee (basis points), annual rate, and observation-frequency
    rules reuse TradingConfig. Policies select target eligibility and opening
    protection ordering/activation/rebase; native execution is still deferred.
    """

    initial_capital: float = 100000.0
    transaction_cost_bps: float = 0.1
    risk_free_rate: float = 0.02
    periods_per_year: Optional[float] = None
    rebalance_policy: RebalancePolicy = RebalancePolicy.EVERY_BAR
    stop_conflict_policy: StopConflictPolicy = StopConflictPolicy.STOP_FIRST
    stop_activation_policy: StopActivationPolicy = (
        StopActivationPolicy.AFTER_FILL
    )
    stop_rebase_policy: StopRebasePolicy = StopRebasePolicy.KEEP_PRICE

    def __post_init__(self) -> None:
        for name in (
            "initial_capital",
            "transaction_cost_bps",
            "risk_free_rate",
        ):
            object.__setattr__(
                self, name, _finite_real(getattr(self, name), name)
            )
        common = TradingConfig(
            initial_capital=self.initial_capital,
            transaction_cost_bps=self.transaction_cost_bps,
            risk_free_rate=self.risk_free_rate,
            periods_per_year=self.periods_per_year,
        )
        if common.periods_per_year is not None:
            object.__setattr__(
                self, "periods_per_year", float(common.periods_per_year)
            )
        for name, enum_class in (
            ("rebalance_policy", RebalancePolicy),
            ("stop_conflict_policy", StopConflictPolicy),
            ("stop_activation_policy", StopActivationPolicy),
            ("stop_rebase_policy", StopRebasePolicy),
        ):
            if not isinstance(getattr(self, name), enum_class):
                raise TypeError(f"{name} must be a {enum_class.__name__}")


@dataclass(frozen=True)
class TargetInstruction:
    """A total-position target linked to its originating journal decision."""

    decision_id: int
    target: Union[ExposureTarget, CashTarget]

    def __post_init__(self) -> None:
        if type(self.decision_id) is not int or self.decision_id <= 0:
            raise ValueError("decision_id must be a positive integer")
        StrategyDecision(self.target)


@dataclass(frozen=True)
class TradingContext:
    """Immutable targets and submitted/scheduled/active stop snapshots.

    The original opaque protection_ids remain for existing callers. Appended
    stop fields default to None; mutable lifecycle/journal owners stay private
    to the engine. A stop protects the whole current net position.
    """

    active_target: Optional[TargetInstruction] = None
    pending_target: Optional[TargetInstruction] = None
    protection_ids: Tuple[str, ...] = ()
    pending_stop: Optional[StopSnapshot] = None
    scheduled_stop: Optional[StopSnapshot] = None
    active_stop: Optional[StopSnapshot] = None

    def __post_init__(self) -> None:
        for instruction in (self.active_target, self.pending_target):
            if instruction is not None and not isinstance(
                instruction, TargetInstruction
            ):
                raise TypeError("target context must be TargetInstruction")
        for name, status in (
            ("pending_stop", StopStatus.SUBMITTED),
            ("scheduled_stop", StopStatus.SCHEDULED),
            ("active_stop", StopStatus.ACTIVE),
        ):
            stop = getattr(self, name)
            if stop is not None and (
                not isinstance(stop, StopSnapshot) or stop.status is not status
            ):
                raise TypeError(f"{name} must be a {status.value} StopSnapshot")
        if self.active_stop is not None and self.scheduled_stop is not None:
            raise ValueError(
                "only one resolved stop may protect a net position"
            )
        if isinstance(self.protection_ids, str):
            raise TypeError("protection_ids must be a sequence of strings")
        identifiers = tuple(self.protection_ids)
        if any(not isinstance(item, str) or not item for item in identifiers):
            raise TypeError("protection_ids must contain nonempty strings")
        object.__setattr__(self, "protection_ids", identifiers)


@dataclass(frozen=True)
class TradingState:
    """One marked account delivered with a completed bar, without history.

    Quantity, marked_value and actual_exposure are signed. Price P&L is gross;
    fees are cumulative account-currency costs, already debited from cash.
    Context holds active/pending targets and immutable protection snapshots.
    The engine constructs snapshots; policies do not execute actions here.
    """

    timestamp: pd.Timestamp
    instrument: Optional[Instrument]
    cash: float
    equity: float
    quantity: float
    marked_value: float
    actual_exposure: float
    average_entry: Optional[float]
    gross_realized_pnl: float
    unrealized_pnl: float
    fees: float
    rebalance_policy: RebalancePolicy
    stop_conflict_policy: StopConflictPolicy
    context: TradingContext

    def __post_init__(self) -> None:
        if not isinstance(self.timestamp, pd.Timestamp) or pd.isna(
            self.timestamp
        ):
            raise ValueError("timestamp must be a nonmissing pandas Timestamp")
        if self.instrument is not None and not isinstance(
            self.instrument, Instrument
        ):
            raise TypeError("instrument must be Instrument or None")
        if not isinstance(self.context, TradingContext):
            raise TypeError("context must be TradingContext")
        for name in (
            "cash",
            "equity",
            "quantity",
            "marked_value",
            "actual_exposure",
            "gross_realized_pnl",
            "unrealized_pnl",
            "fees",
        ):
            object.__setattr__(
                self, name, _finite_real(getattr(self, name), name)
            )
        if self.average_entry is not None:
            object.__setattr__(
                self,
                "average_entry",
                _finite_real(self.average_entry, "average_entry"),
            )
        for name, enum_class in (
            ("rebalance_policy", RebalancePolicy),
            ("stop_conflict_policy", StopConflictPolicy),
        ):
            if not isinstance(getattr(self, name), enum_class):
                raise TypeError(f"{name} must be a {enum_class.__name__}")


class EventDrivenStrategy(ABC):
    """Implement only on_bar; no full-frame loader or signal method required."""

    def __init__(self, config: Optional[EventConfig] = None) -> None:
        if config is not None and not isinstance(config, EventConfig):
            raise TypeError("config must be EventConfig")
        self.config = config if config is not None else EventConfig()

    @abstractmethod
    def on_bar(
        self, bar: OHLCVBar, state: TradingState
    ) -> Optional[StrategyDecision]:
        """Decide after a completed bar for the next eligible opening.

        Args:
            bar: Delivered immutable observation, without future rows.
            state: Immutable marked account and instruction context. The
                separate engine-owned journal is not copied into callbacks.

        Returns:
            A target and/or typed stop instruction, or None to retain both.
            Native stop commands currently fail explicitly at the engine boundary.
            External feature causality remains the strategy author's duty.
        """
