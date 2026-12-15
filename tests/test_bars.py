"""Verify lazy immutable rows without introducing an event-driven engine."""

from dataclasses import FrozenInstanceError

import pandas as pd
import pytest

import base_strategy
import data_models
from base_strategy import TradingStrategy


@pytest.fixture(name="normalized")
def make_normalized() -> pd.DataFrame:
    """Use the public loader to establish chronological nanosecond labels."""
    strategy = TradingStrategy()
    strategy.load_data(
        pd.DataFrame(
            {
                "date": pd.date_range(
                    "2024-01-01 00:00:00.000000123",
                    periods=200,
                    tz="Asia/Kolkata",
                ),
                "close": [100.5] * 200,
                "integer feature": pd.Series(
                    [9007199254740993] * 200, dtype="int64"
                ),
                "bool?": [True] * 200,
                "missing": pd.Series([None] * 200, dtype="Int64"),
                "text": ["first", "second"] + ["later"] * 198,
            }
        ).iloc[::-1]
    )
    return strategy.price_data


def test_lazy_bar_api_is_available() -> None:
    """Expose the planned reusable iterator and typed immutable row model."""
    assert callable(getattr(base_strategy, "iter_bars", None))
    assert callable(getattr(data_models, "OHLCVBar", None))


@pytest.mark.parametrize(
    "columns",
    [(), ("open",), ("open", "high", "low"), ("open", "high", "low", "volume")],
)
def test_bar_values_order_missing_cells_and_feature_types(
    normalized: pd.DataFrame,
    columns: tuple,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Keep scalars precise, normalize only optional market missing cells."""
    assert callable(getattr(base_strategy, "iter_bars", None))
    for name in columns:
        normalized[name] = pd.Series(
            [101.0, None] * 100, index=normalized.index, dtype="Float64"
        )
    original = normalized.copy(deep=True)
    caplog.clear()
    bars = list(base_strategy.iter_bars(normalized))
    assert len(bars) == 200
    assert [
        observation.timestamp for observation in bars
    ] == normalized.index.tolist()
    assert bars[0].timestamp == pd.Timestamp(
        "2024-01-01 00:00:00.000000123", tz="Asia/Kolkata"
    )
    assert isinstance(bars[0], data_models.OHLCVBar)
    assert bars[0].close == 100.5
    for name in ("open", "high", "low", "volume"):
        assert getattr(bars[0], name) == (101.0 if name in columns else None)
        assert getattr(bars[1], name) is None
    assert bars[0].extras["integer feature"] == 9007199254740993
    assert isinstance(bars[0].extras["integer feature"], int)
    assert bars[0].extras["bool?"] is True
    assert bars[0].extras["missing"] is pd.NA
    assert bars[0].extras["text"] == "first"
    assert set(bars[0].extras) == {
        "integer feature",
        "bool?",
        "missing",
        "text",
    }
    pd.testing.assert_frame_equal(normalized, original)
    assert not caplog.records


@pytest.mark.parametrize(
    "column,value",
    [
        ("close", None),
        ("close", float("nan")),
        ("close", float("inf")),
        ("close", 0),
        ("close", -1),
        ("close", "100"),
        ("open", "bad"),
        ("high", [101]),
        ("low", 1 + 2j),
        ("volume", "1000"),
    ],
)
def test_unusable_bar_market_values_are_rejected(
    normalized: pd.DataFrame,
    column: str,
    value: object,
) -> None:
    """Do not turn missing closes or malformed optional prices into bars."""
    assert callable(getattr(base_strategy, "iter_bars", None))
    normalized[column] = pd.Series(
        [value] * 200, index=normalized.index, dtype=object
    )
    with pytest.raises(ValueError, match=column):
        next(base_strategy.iter_bars(normalized))


def test_bar_fields_extras_and_source_are_isolated(
    normalized: pd.DataFrame,
) -> None:
    """Frozen fields and copied mapping prevent mutation of yielded values."""
    assert callable(getattr(base_strategy, "iter_bars", None))
    iterator = base_strategy.iter_bars(normalized)
    first = next(iterator)
    second = next(iterator)
    normalized.iloc[0, normalized.columns.get_loc("close")] = 999.0
    normalized.iloc[0, normalized.columns.get_loc("text")] = "changed"
    assert first.close == 100.5
    assert first.extras["text"] == "first"
    assert second.extras["text"] == "second"
    with pytest.raises(FrozenInstanceError):
        first.close = 0
    with pytest.raises(TypeError):
        first.extras["text"] = "changed"
    extras = {"feature": 7}
    observation = data_models.OHLCVBar(
        timestamp=first.timestamp, close=100, extras=extras
    )
    extras["feature"] = 9
    assert observation.extras["feature"] == 7


def test_bar_construction_is_lazy_and_leaves_frame_unchanged(
    normalized: pd.DataFrame,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Partial consumption constructs exactly the requested number of bars."""
    assert callable(getattr(base_strategy, "iter_bars", None))
    original = normalized.copy(deep=True)
    real_bar = data_models.OHLCVBar
    calls = []

    def record_bar(**kwargs: object) -> object:
        calls.append(kwargs)
        return real_bar(**kwargs)

    monkeypatch.setattr(base_strategy, "OHLCVBar", record_bar)
    iterator = base_strategy.iter_bars(normalized)
    assert calls == []
    assert iter(iterator) is iterator
    next(iterator)
    assert len(calls) == 1
    next(iterator)
    assert len(calls) == 2
    iterator.close()
    pd.testing.assert_frame_equal(normalized, original)


def test_mutable_custom_payloads_are_not_supported(
    normalized: pd.DataFrame,
) -> None:
    """Reject nested mutable features rather than promise recursive freezing."""
    assert callable(getattr(base_strategy, "iter_bars", None))
    normalized["nested"] = [{"value": 1} for _ in range(200)]
    with pytest.raises(ValueError, match="scalar"):
        next(base_strategy.iter_bars(normalized))


def test_custom_missing_values_and_nonstring_names_are_retained(
    normalized: pd.DataFrame,
) -> None:
    """Extras retain scalar missing values and names without renaming."""
    normalized[7] = None
    normalized["float missing"] = float("nan")
    observation = next(base_strategy.iter_bars(normalized))
    assert observation.extras[7] is None
    assert pd.isna(observation.extras["float missing"])
    assert "7" not in observation.extras
