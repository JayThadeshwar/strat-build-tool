"""Verify indicator exposure rules and independence from future prices."""

from typing import Dict, List, Type

import pandas as pd
import pytest

from base_strategy import TradingStrategy
from strategies.ema_strategy import EMAStrategy
from strategies.ma_strategy import SimpleMAStrategy


def load_prices(strategy: TradingStrategy, prices: List[float]) -> None:
    """Load synthetic daily closes without using a market-data provider."""
    strategy.load_data(
        price_data=pd.DataFrame(
            {
                "date": pd.date_range("2020-01-01", periods=len(prices)),
                "close": prices,
            }
        )
    )


@pytest.mark.parametrize("direction", [1, -1])
def test_sma_warms_up_then_tracks_trend(direction: int) -> None:
    """Stay flat until both windows are ready, then take trend exposure."""
    strategy = SimpleMAStrategy(short_window=3, long_window=5)
    load_prices(strategy, [300.0 + direction * i for i in range(200)])

    signals = strategy.generate_signals()

    assert signals.index.equals(strategy.price_data.index)
    assert signals.iloc[:4].eq(0).all()
    assert signals.iloc[4:].eq(direction).all()


@pytest.mark.parametrize("direction", [1, -1])
def test_ema_tracks_trend_without_full_window_warmup(direction: int) -> None:
    """Use recursively initialized EMAs to take exposure after row zero."""
    strategy = EMAStrategy(short_span=3, long_span=5)
    load_prices(strategy, [300.0 + direction * i for i in range(200)])

    signals = strategy.generate_signals()

    assert signals.index.equals(strategy.price_data.index)
    assert signals.iloc[0] == 0
    assert signals.iloc[1:].eq(direction).all()


@pytest.mark.parametrize(
    "strategy_class, parameters",
    [
        (SimpleMAStrategy, {"short_window": 3, "long_window": 5}),
        (EMAStrategy, {"short_span": 3, "long_span": 5}),
    ],
)
def test_equal_averages_produce_flat_exposure(
    strategy_class: Type[TradingStrategy], parameters: Dict[str, int]
) -> None:
    """Keep constant-price inputs flat for either moving-average strategy."""
    strategy = strategy_class(**parameters)
    load_prices(strategy, [100.0] * 200)

    assert strategy.generate_signals().eq(0).all()


@pytest.mark.parametrize(
    "strategy_class, parameters",
    [
        (SimpleMAStrategy, {"short_window": 3, "long_window": 5}),
        (EMAStrategy, {"short_span": 3, "long_span": 5}),
    ],
)
def test_future_prices_do_not_change_prior_signals(
    strategy_class: Type[TradingStrategy], parameters: Dict[str, int]
) -> None:
    """Changing only future data must preserve every earlier exposure."""
    original = strategy_class(**parameters)
    perturbed = strategy_class(**parameters)
    prices = [100.0 + i for i in range(200)]
    changed_prices = prices[:100] + [199.0 - i for i in range(100)]
    load_prices(original, prices)
    load_prices(perturbed, changed_prices)

    original_signals = original.generate_signals()
    perturbed_signals = perturbed.generate_signals()

    pd.testing.assert_series_equal(
        original_signals.iloc[:100], perturbed_signals.iloc[:100]
    )
    assert original_signals.iloc[-1] == 1
    assert perturbed_signals.iloc[-1] == -1
