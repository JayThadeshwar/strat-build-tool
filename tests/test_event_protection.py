"""Test internal chronology with controlled fake exits, not native stops."""

from typing import Optional

import pandas as pd
import pytest

from data_models import OHLCVBar
from event_execution import EventEngine
from event_strategy import (
    CashTarget,
    EventConfig,
    EventDrivenStrategy,
    StopConflictPolicy,
    StrategyDecision,
    TradingState,
)
from trading_ledger import ExecutionPhase, RecordKind


class FakeProtection:
    """An armed old-long exit at one prescribed bar, with observable calls."""

    def __init__(self, intrabar: bool = False) -> None:
        self.armed = True
        self.intrabar = intrabar
        self.calls = []

    def at_open(self, state: TradingState, price: float) -> bool:
        """Receive only current opening state/price, never a future range."""
        self.calls.append(("opening", state.quantity, price))
        return self.armed and state.timestamp.day == 3 and not self.intrabar

    def within_bar(self, state: TradingState, bar: OHLCVBar) -> Optional[float]:
        """Use an explicit fixture price; no range-trigger pricing algorithm."""
        self.calls.append(("intrabar", state.quantity, bar.close))
        if self.armed and bar.timestamp.day == 3 and self.intrabar:
            return 90
        return None

    def invalidate(self) -> None:
        """Old long protection can never become a short exit."""
        self.calls.append(("invalidate",))
        self.armed = False


class IncreaseStrategy(EventDrivenStrategy):
    """Place a pending change against the fake exit, optionally re-enter."""

    def __init__(
        self, config: EventConfig, change: float, reenter: bool
    ) -> None:
        super().__init__(config)
        self.change = change
        self.reenter = reenter
        self.states = []

    def on_bar(
        self, bar: OHLCVBar, state: TradingState
    ) -> Optional[StrategyDecision]:
        self.states.append(state)
        targets = {1: 200, 2: self.change}
        if self.reenter:
            targets[3] = 100
        return (
            StrategyDecision(CashTarget(targets[bar.timestamp.day]))
            if bar.timestamp.day in targets
            else None
        )


def execute(policy, change=400, intrabar=False, reenter=False) -> tuple:
    """Install the internal fake without exposing stop submission to users."""
    config = EventConfig(
        initial_capital=1000,
        transaction_cost_bps=10,
        stop_conflict_policy=policy,
    )
    strategy = IncreaseStrategy(config, change, reenter)
    engine = EventEngine(config)
    fake = FakeProtection(intrabar)
    engine._protection = fake
    data = pd.DataFrame(
        {"open": [100] * 4, "close": [100] * 4},
        index=pd.date_range("2024-01-01", periods=4),
    )
    portfolio = engine.run(strategy, data)
    return portfolio, engine.journal, fake, strategy


@pytest.mark.parametrize(
    "policy, deltas, equity",
    [
        (StopConflictPolicy.STOP_FIRST, [2, -2], 999.6),
        (StopConflictPolicy.TARGET_FIRST, [2, 2, -4], 999.2),
    ],
)
def test_open_conflict_order_and_cancellation(policy, deltas, equity) -> None:
    """Opening policy changes fills/costs and audits cancelled targets."""
    portfolio, journal, fake, strategy = execute(policy)
    fills = [r for r in journal if r.fill]
    assert [r.fill.quantity for r in fills] == deltas
    assert all(r.location.phase is ExecutionPhase.OPENING for r in fills)
    assert portfolio.iloc[-1]["portfolio_value"] == pytest.approx(equity)
    assert portfolio["quantity"].tolist() == [0, 2, 0, 0]
    assert strategy.states[2].context.active_target is None
    assert strategy.states[2].context.pending_target is None
    assert any(
        r.kind is RecordKind.CANCELLATION
        and "protection exit" in r.location.reason
        for r in journal
    )
    assert any(
        r.location.reason == f"opening policy: {policy.value}" for r in journal
    )
    expected_quantity = 2 if policy is StopConflictPolicy.STOP_FIRST else 4
    assert ("opening", expected_quantity, 100) in fake.calls
    assert ("invalidate",) in fake.calls


@pytest.mark.parametrize("change, final_quantity", [(0, 0), (-400, -4)])
def test_target_first_invalidates_closed_or_reversed_protection(
    change, final_quantity
) -> None:
    """An old-long exit cannot fire against flat or newly short holdings."""
    portfolio, journal, fake, _ = execute(
        StopConflictPolicy.TARGET_FIRST, change
    )
    assert portfolio.iloc[-1]["quantity"] == final_quantity
    assert not any(r.location.reason == "protection exit" for r in journal)
    assert fake.armed is False
    assert any("invalidate old-side" in r.location.reason for r in journal)
    if change < 0:
        assert fake.calls.index(("invalidate",)) < fake.calls.index(
            ("opening", -4, 100)
        )


@pytest.mark.parametrize("policy", list(StopConflictPolicy))
def test_intrabar_exit_follows_open_fills_and_fresh_decision_waits(
    policy,
) -> None:
    """Intrabar exits preserve opening fills; new decisions wait until open."""
    portfolio, journal, _, strategy = execute(
        policy, intrabar=True, reenter=True
    )
    fills = [r for r in journal if r.fill]
    assert [r.fill.quantity for r in fills] == [2, 2, -4, 1]
    assert [r.location.phase for r in fills] == [
        ExecutionPhase.OPENING,
        ExecutionPhase.OPENING,
        ExecutionPhase.INTRABAR,
        ExecutionPhase.OPENING,
    ]
    assert [r.fill.price for r in fills] == [100, 100, 90, 100]
    assert portfolio["quantity"].tolist() == [0, 2, 0, 1]
    assert portfolio.iloc[-1]["portfolio_value"] == pytest.approx(959.14)
    assert strategy.states[2].context.active_target is None
    assert fills[-1].location.timestamp == pd.Timestamp("2024-01-04")
