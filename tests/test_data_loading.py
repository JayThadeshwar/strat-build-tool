"""Verify data-loading validation boundaries and isolated provider calls."""

import pandas as pd
import pytest

from base_strategy import TradingStrategy


@pytest.fixture(name="prices")
def make_prices() -> pd.DataFrame:
    """Return valid prices at the minimum supported history length."""
    return pd.DataFrame(
        {
            "date": pd.bdate_range("2024-01-01", periods=200),
            "close": [100.0 + i / 10 for i in range(200)],
        }
    )


def test_minimum_history_loads_in_date_order(prices: pd.DataFrame) -> None:
    """Exactly 200 rows are accepted and sorted chronologically."""
    strategy = TradingStrategy()
    strategy.load_data(price_data=prices.iloc[::-1])

    pd.testing.assert_frame_equal(strategy.price_data, prices.set_index("date"))


def test_short_history_is_rejected(prices: pd.DataFrame) -> None:
    """A history one row below the minimum fails validation."""
    with pytest.raises(ValueError, match="minimum 200 required"):
        TradingStrategy().load_data(price_data=prices.iloc[:-1])


@pytest.mark.parametrize("missing_column", ["date", "close"])
def test_required_columns_are_checked(
    prices: pd.DataFrame, missing_column: str
) -> None:
    """Both date and close must be supplied by DataFrame callers."""
    with pytest.raises(ValueError, match="'date' and 'close'"):
        TradingStrategy().load_data(
            price_data=prices.drop(columns=missing_column)
        )


@pytest.mark.parametrize("invalid_price", [0.0, -0.1])
def test_nonpositive_prices_are_rejected(
    prices: pd.DataFrame, invalid_price: float
) -> None:
    """Zero and negative prices cannot enter the simulation."""
    prices.loc[50, "close"] = invalid_price

    with pytest.raises(ValueError, match="Negative or zero prices"):
        TradingStrategy().load_data(price_data=prices)


@pytest.mark.parametrize("missing_count", [1, 10])
def test_missing_prices_up_to_five_percent_are_forward_filled(
    prices: pd.DataFrame, missing_count: int
) -> None:
    """Interior gaps at or below five percent use the preceding price."""
    prices.loc[1:missing_count, "close"] = float("nan")
    strategy = TradingStrategy()
    strategy.load_data(price_data=prices)

    assert strategy.price_data["close"].notna().all()
    assert (
        strategy.price_data["close"].iloc[1 : missing_count + 1] == 100.0
    ).all()
    assert (
        strategy.price_data["close"].iloc[missing_count + 1]
        == prices["close"].iloc[missing_count + 1]
    )


def test_missing_prices_above_five_percent_are_rejected(
    prices: pd.DataFrame,
) -> None:
    """Eleven missing prices out of 200 exceed the accepted threshold."""
    prices.loc[1:11, "close"] = float("nan")

    with pytest.raises(ValueError, match="Excessive missing data"):
        TradingStrategy().load_data(price_data=prices)


@pytest.mark.parametrize("multi_index", [False, True])
def test_yahoo_prices_are_normalized_without_network(
    prices: pd.DataFrame,
    monkeypatch: pytest.MonkeyPatch,
    multi_index: bool,
) -> None:
    """Provider columns and ticker text normalize to the strategy contract."""
    downloaded = prices.set_index("date").rename(columns={"close": "Close"})
    if multi_index:
        downloaded.columns = pd.MultiIndex.from_tuples([("Close", "AAPL")])
    calls = []

    def fake_download(
        ticker: str, *, start: str, end: str, progress: bool, auto_adjust: bool
    ) -> pd.DataFrame:
        calls.append((ticker, start, end, progress, auto_adjust))
        return downloaded.copy()

    monkeypatch.setattr("base_strategy.yf.download", fake_download)
    strategy = TradingStrategy()
    strategy.load_data(ticker=" aapl ", start="2024-01-01", end="2025-01-01")

    assert calls == [("AAPL", "2024-01-01", "2025-01-01", False, True)]
    pd.testing.assert_frame_equal(strategy.price_data, prices.set_index("date"))


def test_empty_yahoo_response_reports_missing_data(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An empty provider response becomes an actionable loading error."""
    monkeypatch.setattr(
        "base_strategy.yf.download", lambda *args, **kwargs: pd.DataFrame()
    )

    with pytest.raises(ValueError, match="No data retrieved for ticker AAPL"):
        TradingStrategy().load_data(
            ticker="AAPL", start="2024-01-01", end="2025-01-01"
        )


def test_yahoo_failure_reports_provider_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Provider failures are surfaced to callers with useful context."""

    def fail_download(*args: object, **kwargs: object) -> pd.DataFrame:
        raise ConnectionError("provider unavailable")

    monkeypatch.setattr("base_strategy.yf.download", fail_download)
    with pytest.raises(ValueError, match="provider unavailable"):
        TradingStrategy().load_data(
            ticker="AAPL", start="2024-01-01", end="2025-01-01"
        )


def test_missing_data_source_is_rejected() -> None:
    """A strategy requires either a DataFrame or complete ticker inputs."""
    with pytest.raises(ValueError, match="Must provide either price_data"):
        TradingStrategy().load_data()


def test_yahoo_adjusted_price_policy_is_explicit(
    prices: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pin adjusted closes to protect against provider default changes."""
    calls = []

    def download(_ticker: str, **kwargs: object) -> pd.DataFrame:
        calls.append(kwargs)
        return prices.set_index("date").rename(columns={"close": "Close"})

    monkeypatch.setattr("base_strategy.yf.download", download)
    strategy = TradingStrategy()
    strategy.load_data(ticker="AAPL", start="2024-01-01", end="2025-01-01")

    assert calls[0].get("auto_adjust") is True
    pd.testing.assert_series_equal(
        strategy.price_data["close"], prices.set_index("date")["close"]
    )
