"""Independent event strategy contracts; event simulation is not yet available."""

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

    These selections reserve the planned contract; native stops are not yet
    supported and StrategyDecision deliberately has no stop payload.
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

    Negative means short and zero means flat. Future execution sizes against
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


@dataclass(frozen=True)
class StrategyDecision:
    """An immutable total-position target instruction for the next opening.

    A callback's None return retains the active instruction; a zero target
    requests flat. Repeating a target is still an explicit decision.
    """

    target: Union[ExposureTarget, CashTarget]

    def __post_init__(self) -> None:
        if not isinstance(self.target, (ExposureTarget, CashTarget)):
            raise TypeError("target must be ExposureTarget or CashTarget")


@dataclass(frozen=True)
class EventConfig:
    """Frozen event settings independent of legacy stake and exposure mode.

    Common capital, fee (basis points), annual rate, and observation-frequency
    rules reuse TradingConfig. Policies describe future execution only; their
    presence does not enable an event loop or native stop support.
    """

    initial_capital: float = 100000.0
    transaction_cost_bps: float = 0.1
    risk_free_rate: float = 0.02
    periods_per_year: Optional[float] = None
    rebalance_policy: RebalancePolicy = RebalancePolicy.EVERY_BAR
    stop_conflict_policy: StopConflictPolicy = StopConflictPolicy.STOP_FIRST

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
    """Immutable instruction context, without history or native stop payloads.

    Protection IDs describe engine-owned protection context only; they neither
    submit stops nor specify triggers. The event loop owns context transitions.
    """

    active_target: Optional[TargetInstruction] = None
    pending_target: Optional[TargetInstruction] = None
    protection_ids: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for instruction in (self.active_target, self.pending_target):
            if instruction is not None and not isinstance(
                instruction, TargetInstruction
            ):
                raise TypeError("target context must be TargetInstruction")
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
    Context holds active/pending instructions and opaque protection IDs.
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
            A total-position instruction, or None to retain the active target.
            External feature causality remains the strategy author's duty.
        """
