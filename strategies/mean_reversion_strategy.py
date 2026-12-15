"""Long-only completed-close mean reversion with engine-owned protection."""

from collections import deque
from numbers import Integral
from statistics import mean
from typing import Deque, Optional, Union

from data_models import OHLCVBar
from event_strategy import (
    CashTarget,
    EntryRelativeStop,
    EventConfig,
    EventDrivenStrategy,
    ExposureTarget,
    StrategyDecision,
    TradingState,
    _finite_real,
)


class MeanReversionWithStopLoss(EventDrivenStrategy):
    """Enter below a rolling mean and attach native entry-relative protection.

    Each instance owns a bounded completed-close window for one run. Holding
    returns None, preserving native stop identity and configured rebalancing.
    No fills, stop prices or account values are calculated by this strategy.
    """

    def __init__(
        self,
        lookback: int = 20,
        entry_threshold: float = 0.02,
        stop_distance: float = 0.05,
        entry_target: Union[ExposureTarget, CashTarget] = ExposureTarget(0.5),
        config: Optional[EventConfig] = None,
    ) -> None:
        """Configure a long-only strategy without changing engine policies.

        Args:
            lookback: Integer count of completed closes, at least two.
            entry_threshold: Strict fractional discount below the current SMA.
            stop_distance: Fractional distance from the actual entry fill.
            entry_target: Positive equity fraction or account-currency notional.
            config: Engine settings; None retains EventConfig defaults.

        Raises:
            ValueError: Invalid window, fraction, or nonpositive entry target.
            TypeError: Untyped target or invalid event configuration.
        """
        super().__init__(config)
        if (
            isinstance(lookback, bool)
            or not isinstance(lookback, Integral)
            or lookback < 2
        ):
            raise ValueError("lookback must be an integer at least two")
        self.lookback = int(lookback)
        self.entry_threshold = _finite_real(entry_threshold, "entry_threshold")
        if not 0 < self.entry_threshold < 1:
            raise ValueError("entry_threshold must be between zero and one")
        self.stop_distance = EntryRelativeStop(stop_distance).distance
        # Shared decisions/targets own type and numeric validation. Only the
        # long-only restriction belongs to this strategy.
        StrategyDecision(target=entry_target)
        amount = (
            entry_target.amount
            if isinstance(entry_target, CashTarget)
            else entry_target.fraction
        )
        if amount <= 0:
            raise ValueError("entry_target must be positive")
        self.entry_target = entry_target
        self._closes: Deque[float] = deque(maxlen=self.lookback)

    def on_bar(
        self, bar: OHLCVBar, state: TradingState
    ) -> Optional[StrategyDecision]:
        """Include this completed close, then decide for the following open.

        Args:
            bar: Current completed observation, without future history.
            state: Engine-owned marked account after any native stop exit.

        Returns:
            A protected entry while flat below the strict threshold, a zero
            target while long at/above the SMA, or None during warm-up/holding.
        """
        self._closes.append(bar.close)
        if len(self._closes) < self.lookback:
            return None
        average = mean(self._closes)
        if state.quantity == 0 and bar.close < average * (
            1 - self.entry_threshold
        ):
            return StrategyDecision(
                self.entry_target, EntryRelativeStop(self.stop_distance)
            )
        if state.quantity > 0 and bar.close >= average:
            return StrategyDecision(ExposureTarget(0))
        return None
