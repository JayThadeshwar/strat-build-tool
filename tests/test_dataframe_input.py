"""Protect public supplied-data grids, identity, isolation, and provenance."""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import pandas as pd
import pytest

from backtester import Backtester
from base_strategy import TradingConfig, TradingStrategy
from data_models import DataMetadata, Instrument
from strategies.ema_strategy import EMAStrategy
from strategies.ma_strategy import SimpleMAStrategy


@pytest.fixture(name="frame")
def make_frame() -> pd.DataFrame:
    """Provide two literal market moves and typed custom features."""
    return pd.DataFrame(
        {
            "date": pd.bdate_range("2024-01-01", periods=200),
            "close": [100.0, 120.0] + [108.0] * 198,
            "trade signal": pd.Series([1, 1] + [0] * 198, dtype="int8"),
            "flag": pd.Series([True, False] * 100, dtype="boolean"),
            "category": pd.Categorical(["up", "down"] * 100),
            "nullable": pd.Series([1, None] * 100, dtype="Int64"),
        }
    )


class FeatureStrategy(TradingStrategy):
    """Read the literal caller feature through the existing vectorized API."""

    def generate_signals(self) -> pd.Series:
        """Use the supplied exposure rather than deriving test expectations."""
        return self.price_data["trade signal"]

    def on_bar(self, _bar: object) -> None:
        """Fail if this increment accidentally introduces event dispatch."""
        pytest.fail("Vectorized execution must not dispatch bars")


@pytest.mark.parametrize("labeled", [False, True])
def test_dataframe_precedence_full_history_and_feature_dtypes(
    frame: pd.DataFrame,
    labeled: bool,
) -> None:
    """Dates label a request without filtering or fetching supplied input."""
    options = (
        {"ticker": " example ", "start": "2099", "end": "2100"}
        if labeled
        else {}
    )
    metadata = DataMetadata(source="caller", interval="1d")
    instrument = Instrument("EXAMPLE", currency="USD") if labeled else None
    direct = FeatureStrategy()
    direct.load_data(frame, instrument=instrument, metadata=metadata, **options)
    pd.testing.assert_frame_equal(direct.price_data, frame.set_index("date"))
    assert direct.instrument == instrument
    assert direct.metadata == metadata
    direct.execute_trades()
    assert direct.portfolio["signal"].tolist() == [1, 1] + [0] * 198
    runner = Backtester(
        price_data=frame, instrument=instrument, metadata=metadata, **options
    )
    result = runner.run_backtest(FeatureStrategy, [{}])
    assert result.attrs["succeeded"] == 1
    assert result.columns.tolist() == [
        "total_return",
        "annual_return",
        "sharpe_ratio",
        "max_drawdown",
    ]


def test_identity_resolution_and_direct_reload(frame: pd.DataFrame) -> None:
    """An explicit identity wins; new direct loads discard old context."""
    strategy = TradingStrategy()
    supplied = Instrument(" example ", exchange="test")
    strategy.load_data(
        frame,
        ticker="EXAMPLE",
        instrument=supplied,
        metadata=DataMetadata(source="first"),
    )
    assert strategy.instrument == supplied
    strategy.load_data(frame, ticker=" second ")
    assert strategy.instrument == Instrument("SECOND")
    assert strategy.metadata == DataMetadata()
    strategy.load_data(frame)
    assert strategy.instrument is None
    assert strategy.metadata == DataMetadata()
    with pytest.raises(ValueError, match="conflict"):
        strategy.load_data(frame, ticker="OTHER", instrument=supplied)
    with pytest.raises(ValueError, match="conflict"):
        Backtester(price_data=frame, ticker="OTHER", instrument=supplied)


@pytest.mark.parametrize("missing", ["close", "date"])
def test_invalid_supplied_data_never_falls_back_to_provider(
    frame: pd.DataFrame,
    missing: str,
) -> None:
    """Invalid input remains a cached data error even with Yahoo arguments."""
    runner = Backtester(
        "EXAMPLE", "2024", "2025", price_data=frame.drop(columns=missing)
    )
    first = runner.run_backtest(FeatureStrategy, [{}, {}])
    second = runner.run_backtest(FeatureStrategy, [{}])
    assert first.attrs["failed"] == 2
    assert second.attrs["failed"] == 1
    assert "'date' and 'close'" in first.attrs["failures"][0]["error"]
    assert (
        first.attrs["failures"][0]["error"]
        == second.attrs["failures"][0]["error"]
    )


def test_legacy_loader_context_and_run_isolation(
    frame: pd.DataFrame,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Old override keywords see copied models and data before signals."""
    original = frame.copy(deep=True)
    metadata = DataMetadata(source="caller", price_basis="raw")
    instrument = Instrument("EXAMPLE")
    observed = []

    class LegacyLoader(FeatureStrategy):
        """Keep the legacy loader signature and mutate only owned values."""

        def load_data(self, price_data=None, ticker=None) -> None:
            assert self.instrument == instrument
            assert self.metadata == metadata
            super().load_data(price_data=price_data, ticker=ticker)

        def generate_signals(self) -> pd.Series:
            pd.testing.assert_frame_equal(
                self.price_data, original.set_index("date")
            )
            observed.append((self.instrument, self.metadata))
            signals = super().generate_signals().copy()
            self.price_data.iloc[0, 0] = 500.0
            self.price_data["flag"] = False
            self.instrument = Instrument("REPLACED")
            self.metadata = DataMetadata(source="replaced")
            self.config.transaction_cost_bps = 0
            return signals

    runner = Backtester(
        price_data=frame, instrument=instrument, metadata=metadata
    )
    frame.loc[0, "close"] = 999.0
    frame["flag"] = False
    first = runner.run_backtest(LegacyLoader, [{}, {}])
    second = runner.run_backtest(LegacyLoader, [{}])
    assert first.attrs["succeeded"] == 2
    assert second.attrs["succeeded"] == 1
    assert observed == [(instrument, metadata)] * 3
    assert len([r for r in caplog.records if "Missing OHL" in r.message]) == 1
    assert runner.config.transaction_cost_bps == 10
    assert frame.loc[0, "close"] == 999.0


def test_refresh_reuses_constructor_copy_and_clears_history(
    frame: pd.DataFrame,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Refresh revalidates retained input without using later caller edits."""
    runner = Backtester(price_data=frame)
    assert runner.run_backtest(FeatureStrategy, []).empty
    assert runner.save_data_snapshot(str(tmp_path)) is None
    assert not caplog.records
    first = runner.run_backtest(FeatureStrategy, [{}])
    frame["close"] = 0.0
    runner.refresh_data()
    assert runner.save_data_snapshot(str(tmp_path)) is None
    second = runner.run_backtest(FeatureStrategy, [{}])
    assert first.attrs["data_sha256"] == second.attrs["data_sha256"]
    assert second.attrs["succeeded"] == 1
    saved = runner.save_data_snapshot(str(tmp_path))
    metadata = json.loads(
        Path(saved["metadata_path"]).read_text(encoding="utf-8")
    )
    assert len(metadata["runs"]) == 1
    assert len([r for r in caplog.records if "Missing OHL" in r.message]) == 2


def test_supplied_label_change_invalidates_without_switching_source(
    frame: pd.DataFrame,
    tmp_path: Path,
) -> None:
    """Changed labels cannot export stale identity or trigger a download."""
    runner = Backtester(price_data=frame)
    runner.run_backtest(FeatureStrategy, [{}])
    runner.ticker = " new "
    runner.start = "2099"
    assert runner.save_data_snapshot(str(tmp_path)) is None
    result = runner.run_backtest(FeatureStrategy, [{}])
    assert result.attrs["succeeded"] == 1
    saved = runner.save_data_snapshot(str(tmp_path))
    metadata = json.loads(
        Path(saved["metadata_path"]).read_text(encoding="utf-8")
    )
    assert metadata["ticker"] == "NEW"
    assert metadata["instrument"]["symbol"] == "NEW"
    assert metadata["source"] == "provided_data"
    assert metadata["provider"] is None
    assert metadata["requested_start"] == "2099"
    assert len(metadata["runs"]) == 1


@pytest.mark.parametrize("labeled", [False, True])
def test_full_snapshot_bytes_metadata_and_replay(
    frame: pd.DataFrame,
    tmp_path: Path,
    labeled: bool,
) -> None:
    """Hash exact full-column bytes and keep caller labels separate from facts."""
    frame = frame.drop(columns=["category", "nullable", "flag"])
    frame["text"] = "feature"
    frame["open"] = 99.0
    frame["high"] = 125.0
    frame["low"] = 98.0
    frame["volume"] = 1000
    instrument = Instrument("EXAMPLE", "USD") if labeled else None
    description = DataMetadata(source="custom", price_basis="unadjusted")
    runner = Backtester(
        price_data=frame, instrument=instrument, metadata=description
    )
    result = runner.run_backtest(FeatureStrategy, [{}])
    saved = runner.save_data_snapshot(str(tmp_path))
    content = Path(saved["data_path"]).read_bytes()
    assert content == frame.to_csv(
        index=False, lineterminator="\n", float_format="%.17g"
    ).encode("utf-8")
    assert content.startswith(
        b"date,close,trade signal,text,open,high,low,volume\n"
    )
    assert b"\r" not in content
    digest = hashlib.sha256(content).hexdigest()
    assert saved["sha256"] == result.attrs["data_sha256"] == digest
    details = json.loads(
        Path(saved["metadata_path"]).read_text(encoding="utf-8")
    )
    assert details["sha256"] == digest
    assert details["instrument"] == (asdict(instrument) if instrument else None)
    assert details["metadata"] == asdict(description)
    assert details["source"] == "provided_data"
    assert details["provider"] is None
    assert details["provider_options"] == {}
    assert details["requested_start"] is None
    assert details["requested_end"] is None
    assert details["columns"] == [
        {"name": name, "dtype": str(dtype)}
        for name, dtype in frame.dtypes.items()
    ]
    assert details["ticker"] == ("EXAMPLE" if labeled else "provided_data")
    replay = pd.read_csv(
        saved["data_path"], parse_dates=["date"], float_precision="round_trip"
    )
    replay_result = Backtester(price_data=replay).run_backtest(
        FeatureStrategy, [{}]
    )
    pd.testing.assert_frame_equal(result, replay_result)
    frame["text"] = "different"
    changed = Backtester(price_data=frame).run_backtest(FeatureStrategy, [{}])
    assert changed.attrs["data_sha256"] != digest
    assert changed["total_return"].iloc[0] == result["total_return"].iloc[0]


@pytest.mark.parametrize("multi_index", [False, True])
def test_yahoo_full_ohlcv_and_instrument_only_source(
    frame: pd.DataFrame,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    multi_index: bool,
) -> None:
    """Retain adjusted provider OHLC and untouched volume in either layout."""
    provider = (
        frame[["date", "close"]]
        .set_index("date")
        .rename(columns={"close": "Close"})
    )
    for name, value in [
        ("Open", 99.0),
        ("High", 125.0),
        ("Low", 98.0),
        ("Volume", 1000),
    ]:
        provider[name] = value
    expected = provider.rename(
        columns={name: name.lower() for name in provider}
    ).copy()
    if multi_index:
        provider.columns = pd.MultiIndex.from_tuples(
            [(name, "EXAMPLE") for name in provider]
        )
    calls = []

    def download(ticker: str, **kwargs: object) -> pd.DataFrame:
        calls.append((ticker, kwargs))
        return provider

    monkeypatch.setattr("base_strategy.yf.download", download)
    strategy = TradingStrategy()
    strategy.load_data(
        instrument=Instrument(" example "), start="2024", end="2025"
    )
    pd.testing.assert_frame_equal(strategy.price_data, expected)
    assert strategy.metadata == DataMetadata(
        source="yfinance", interval="1d", price_basis="adjusted"
    )
    runner = Backtester(
        start="2024",
        end="2025",
        instrument=Instrument("EXAMPLE"),
        metadata=DataMetadata(source="caller", price_basis="claim"),
    )
    assert runner.run_backtest(SimpleMAStrategy, [{}]).attrs["succeeded"] == 1
    saved = runner.save_data_snapshot(str(tmp_path))
    details = json.loads(
        Path(saved["metadata_path"]).read_text(encoding="utf-8")
    )
    assert details["provider"] == "yfinance"
    assert details["provider_options"] == {"auto_adjust": True}
    assert details["provider_interval"] == "1d"
    assert details["provider_price_basis"] == "adjusted"
    assert details["metadata"]["price_basis"] == "claim"
    assert len(calls) == 2
    assert all(
        call
        == (
            "EXAMPLE",
            {
                "start": "2024",
                "end": "2025",
                "progress": False,
                "auto_adjust": True,
            },
        )
        for call in calls
    )


@pytest.mark.parametrize(
    "mode,ending,total",
    [("proportional", 104.5, 0.045), ("fixed_cash", 105.0, 0.05)],
)
def test_features_metadata_and_bars_do_not_change_literal_accounting(
    frame: pd.DataFrame,
    mode: str,
    ending: float,
    total: float,
) -> None:
    """Pin delayed exposure, equity, and return independently of new inputs."""
    strategy = FeatureStrategy(
        TradingConfig(
            initial_capital=100,
            stake=50,
            transaction_cost_bps=0,
            exposure_mode=mode,
            # An unrecognized interval now needs an explicit assumption.
            periods_per_year=252,
        )
    )
    strategy.load_data(frame, metadata=DataMetadata(interval="descriptive"))
    strategy.execute_trades()
    assert strategy.portfolio["unit_position"].tolist() == [0, 1, 1] + [0] * 197
    assert strategy.portfolio["portfolio_value"].iloc[-1] == pytest.approx(
        ending
    )
    assert strategy.calculate_metrics()["cumulative_return"] == pytest.approx(
        total
    )
    runner = Backtester(
        price_data=frame,
        initial_cash=100,
        stake=50,
        commission=0,
        exposure_mode=mode,
    )
    result = runner.run_backtest(FeatureStrategy, [{}])
    assert result["total_return"].iloc[0] == pytest.approx(total)


@pytest.mark.parametrize("strategy_type", [SimpleMAStrategy, EMAStrategy])
@pytest.mark.parametrize("mode", ["proportional", "fixed_cash"])
def test_richer_data_preserves_sma_ema_portfolios_and_fees(
    frame: pd.DataFrame,
    strategy_type: type,
    mode: str,
) -> None:
    """Market/custom additions and descriptive labels leave execution equal."""
    close_only = frame[["date", "close"]]
    frame["open"] = 99.0
    frame["high"] = 125.0
    frame["low"] = 98.0
    config = TradingConfig(
        initial_capital=100,
        stake=50,
        transaction_cost_bps=10,
        exposure_mode=mode,
    )
    legacy = strategy_type(config=config)
    richer = strategy_type(config=config)
    legacy.load_data(close_only)
    richer.load_data(
        frame,
        instrument=Instrument("EXAMPLE"),
        metadata=DataMetadata(interval="1d"),
    )
    legacy.execute_trades()
    richer.execute_trades()
    pd.testing.assert_frame_equal(legacy.portfolio, richer.portfolio)
    assert legacy.calculate_metrics() == richer.calculate_metrics()


def test_modified_custom_loader_input_is_revalidated(
    frame: pd.DataFrame,
) -> None:
    """Snapshot reuse must not bypass validation after an override edits data."""

    class EditingLoader(FeatureStrategy):
        """Introduce an invalid close before delegating to built-in loading."""

        def load_data(self, price_data=None, ticker=None) -> None:
            price_data.loc[0, "close"] = 0.0
            super().load_data(price_data=price_data, ticker=ticker)

    runner = Backtester(price_data=frame)
    result = runner.run_backtest(EditingLoader, [{}])
    assert result.attrs["failed"] == 1
    assert "Negative or zero prices" in result.attrs["failures"][0]["error"]
    assert runner.run_backtest(FeatureStrategy, [{}]).attrs["succeeded"] == 1
    assert frame.loc[0, "close"] == 100.0


def test_custom_validation_and_later_direct_load_keep_their_contracts(
    frame: pd.DataFrame,
) -> None:
    """A subclass validator runs; grid context cannot leak to later loads."""
    observed = []
    instances = []

    class ValidatingStrategy(FeatureStrategy):
        """Record local validation calls and retain the instance for reloading."""

        def _validate_data(self, data: pd.DataFrame, ticker: str) -> None:
            observed.append(ticker)
            super()._validate_data(data, ticker)
            instances.append(self)

    runner = Backtester(
        price_data=frame,
        instrument=Instrument("FIRST"),
        metadata=DataMetadata(source="first"),
    )
    assert runner.run_backtest(ValidatingStrategy, [{}]).attrs["succeeded"] == 1
    assert observed == ["FIRST"]
    instances[0].load_data(frame, ticker="SECOND")
    assert instances[0].instrument == Instrument("SECOND")
    assert instances[0].metadata == DataMetadata()


def test_supplied_acquisition_errors_cache_until_explicit_refresh(
    frame: pd.DataFrame,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Retry normalization exactly once after refresh, never per parameter."""
    calls = []
    original = TradingStrategy._validate_data

    def record_validation(
        self: TradingStrategy, data: pd.DataFrame, ticker: str
    ) -> None:
        calls.append(ticker)
        original(self, data, ticker)

    monkeypatch.setattr(TradingStrategy, "_validate_data", record_validation)
    frame.loc[0, "close"] = 0.0
    runner = Backtester(price_data=frame)
    runner.run_backtest(FeatureStrategy, [{}, {}])
    runner.run_backtest(FeatureStrategy, [{}])
    assert calls == ["provided_data"]
    frame.loc[0, "close"] = 100.0
    runner.refresh_data()
    assert runner.run_backtest(FeatureStrategy, [{}]).attrs["failed"] == 1
    assert calls == ["provided_data", "provided_data"]


def test_supplied_builtin_grids_normalize_once(
    frame: pd.DataFrame,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Share diagnostic ownership across built-in loaders and strategy grids."""
    runner = Backtester(price_data=frame)
    assert (
        runner.run_backtest(SimpleMAStrategy, [{}, {}]).attrs["succeeded"] == 2
    )
    assert runner.run_backtest(EMAStrategy, [{}]).attrs["succeeded"] == 1
    assert [r.message for r in caplog.records] == [
        "Missing OHL columns: open, high, low"
    ]


@pytest.mark.parametrize("richer", [False, True])
def test_snapshot_serialization_has_literal_precision_and_utf8(
    frame: pd.DataFrame,
    tmp_path: Path,
    richer: bool,
) -> None:
    """Pin saved bytes independently, including unchanged close-only CSV."""
    frame = frame[["date", "close"]].copy()
    frame["close"] = 0.1
    header = "date,close\n"
    suffix = ",0.10000000000000001\n"
    if richer:
        frame["feature"] = 0.3
        frame["label"] = "café"
        header = "date,close,feature,label\n"
        suffix = ",0.10000000000000001,0.29999999999999999,café\n"
    runner = Backtester(price_data=frame)
    assert runner.run_backtest(SimpleMAStrategy, [{}]).attrs["succeeded"] == 1
    saved = runner.save_data_snapshot(str(tmp_path))
    expected = (
        header
        + "".join(date.strftime("%Y-%m-%d") + suffix for date in frame["date"])
    ).encode("utf-8")
    assert Path(saved["data_path"]).read_bytes() == expected
    assert saved["sha256"] == hashlib.sha256(expected).hexdigest()


def test_dataframe_attrs_do_not_infer_context(frame: pd.DataFrame) -> None:
    """Only explicit model arguments supply instrument and descriptive labels."""
    frame.attrs.update(symbol="INVENTED", source="yfinance", interval="1h")
    strategy = FeatureStrategy()
    strategy.load_data(frame)
    assert strategy.instrument is None
    assert strategy.metadata == DataMetadata()


def test_missing_source_and_invalid_dates_are_errors(
    frame: pd.DataFrame,
) -> None:
    """Index-only input and automatic string-date parsing are not introduced."""
    runner = Backtester(instrument=Instrument("EXAMPLE"))
    result = runner.run_backtest(SimpleMAStrategy, [{}])
    assert result.attrs["failed"] == 1
    assert (
        "Must provide either price_data" in result.attrs["failures"][0]["error"]
    )
    with pytest.raises(ValueError, match="'date' and 'close'"):
        TradingStrategy().load_data(frame.set_index("date"))
    with pytest.raises(ValueError, match="datetime"):
        TradingStrategy().load_data(frame.assign(date="2024-01-01"))
    frame.loc[0, "date"] = pd.NaT
    with pytest.raises(ValueError, match="must not be missing"):
        TradingStrategy().load_data(frame)


def test_leading_close_missing_is_not_filled_from_future(
    frame: pd.DataFrame,
) -> None:
    """Loading keeps leading missing closes and execution rejects them."""
    frame.loc[0, "close"] = float("nan")
    strategy = FeatureStrategy()
    strategy.load_data(frame)
    assert pd.isna(strategy.price_data["close"].iloc[0])
    with pytest.raises(ValueError, match="finite and positive"):
        strategy.execute_trades()
