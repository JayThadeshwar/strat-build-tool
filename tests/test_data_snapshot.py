"""Verify reproducible data reuse, cache isolation, and snapshot provenance."""

import hashlib
import json
from pathlib import Path
from typing import List

import pandas as pd
import pytest
import yfinance as yf

from backtester import Backtester
from base_strategy import TradingConfig, TradingStrategy
from strategies.ema_strategy import EMAStrategy
from strategies.ma_strategy import SimpleMAStrategy


@pytest.fixture(name="runner")
def make_runner() -> Backtester:
    """Create a runner with enough capital for both exposure conventions."""
    return Backtester(" example ", "2024-01-01", "2025-01-01")


@pytest.fixture(name="provider")
def make_provider(monkeypatch: pytest.MonkeyPatch) -> tuple:
    """Return provider data and recorded requests without network access."""
    source = pd.DataFrame(
        {"Close": [100.0 + index for index in range(200)]},
        index=pd.bdate_range("2024-01-01", periods=200),
    )
    calls = []

    def download(ticker: str, **kwargs: object) -> pd.DataFrame:
        calls.append((ticker, kwargs))
        return source

    monkeypatch.setattr(yf, "download", download)
    return source, calls


def test_snapshot_is_shared_across_parameters_and_strategy_grids(
    runner: Backtester, provider: tuple
) -> None:
    """Download once for SMA and EMA grids using one normalized request key."""
    sma = runner.run_backtest(
        SimpleMAStrategy, [{"short_window": 5}, {"short_window": 10}]
    )
    ema = runner.run_backtest(EMAStrategy, [{"short_span": 5}])

    assert len(provider[1]) == 1
    assert provider[1][0][0] == "EXAMPLE"
    assert sma.attrs["succeeded"] == 2
    assert ema.attrs["succeeded"] == 1
    assert sma.attrs["data_sha256"] == ema.attrs["data_sha256"]


def test_each_strategy_gets_independent_prices_and_config(
    runner: Backtester, provider: tuple
) -> None:
    """Protect cached prices, provider data, and later runs from mutations."""
    observed: List[float] = []

    class MutatingStrategy(TradingStrategy):
        """Modify only the private data and settings supplied to this run."""

        def __init__(self, config: TradingConfig, mutate: bool = False) -> None:
            super().__init__(config)
            self.mutate = mutate

        def generate_signals(self) -> pd.Series:
            observed.append(float(self.price_data["close"].iloc[0]))
            if self.mutate:
                self.price_data.iloc[0, 0] = 123.0
                self.config.transaction_cost_bps = 999.0
            else:
                assert self.config.transaction_cost_bps == 10.0
            return pd.Series(0.0, index=self.price_data.index)

    original = provider[0].copy(deep=True)
    first = runner.run_backtest(
        MutatingStrategy, [{"mutate": True}, {"mutate": False}]
    )
    second = runner.run_backtest(MutatingStrategy, [{}])

    assert first.attrs["failed"] == second.attrs["failed"] == 0
    assert observed == [100.0, 100.0, 100.0]
    assert runner.config.transaction_cost_bps == 10.0
    pd.testing.assert_frame_equal(provider[0], original)
    assert len(provider[1]) == 1


@pytest.mark.parametrize(
    "field,value",
    [("ticker", "SECOND"), ("start", "2023-01-01"), ("end", "2026-01-01")],
)
def test_changed_request_discards_the_old_snapshot(
    runner: Backtester, provider: tuple, field: str, value: str, tmp_path: Path
) -> None:
    """A ticker or date change triggers a fresh acquisition and history."""
    runner.run_backtest(SimpleMAStrategy, [{}])
    setattr(runner, field, value)
    runner.run_backtest(EMAStrategy, [{}])
    saved = runner.save_data_snapshot(str(tmp_path))

    assert len(provider[1]) == 2
    metadata = json.loads(
        Path(saved["metadata_path"]).read_text(encoding="utf-8")
    )
    assert len(metadata["runs"]) == 1
    assert metadata["runs"][0]["strategy"].endswith("EMAStrategy")


def test_refresh_discards_cached_data_and_history(
    runner: Backtester, provider: tuple, tmp_path: Path
) -> None:
    """Explicit refresh delays the new acquisition until the next grid."""
    runner.run_backtest(SimpleMAStrategy, [{}])
    runner.refresh_data()
    assert runner.save_data_snapshot(str(tmp_path)) is None
    assert len(provider[1]) == 1

    runner.run_backtest(EMAStrategy, [{}])
    assert len(provider[1]) == 2


def test_acquisition_failure_is_cached_until_refresh(
    runner: Backtester, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Avoid repeated provider retries while reporting every affected trial."""
    calls = []

    def fail(*_args: object, **_kwargs: object) -> pd.DataFrame:
        calls.append(1)
        raise RuntimeError("provider unavailable")

    monkeypatch.setattr(yf, "download", fail)
    first = runner.run_backtest(SimpleMAStrategy, [{}, {"short_window": 5}])
    second = runner.run_backtest(EMAStrategy, [{}])

    assert len(calls) == 1
    assert first.attrs["failed"] == 2
    assert second.attrs["failed"] == 1
    assert "refresh_data()" in first.attrs["failures"][0]["error"]
    assert "data_sha256" not in first.attrs
    assert runner.save_data_snapshot(str(tmp_path)) is None
    runner.refresh_data()
    runner.run_backtest(SimpleMAStrategy, [{}])
    assert len(calls) == 2


def test_empty_grid_and_export_do_not_fetch_prices(
    runner: Backtester, provider: tuple, tmp_path: Path
) -> None:
    """Avoid network requests or artifacts before any simulation needs data."""
    empty = runner.run_backtest(SimpleMAStrategy, [])

    assert empty.empty
    assert runner.save_data_snapshot(str(tmp_path / "unused")) is None
    assert provider[1] == []
    assert not (tmp_path / "unused").exists()


def test_snapshot_export_hashes_exact_bytes_and_captures_run_settings(
    runner: Backtester, provider: tuple, tmp_path: Path
) -> None:
    """Persist replayable prices and the settings actually used by each run."""
    params = [{"short_window": 5, "long_window": 20}]
    result = runner.run_backtest(SimpleMAStrategy, params)
    params[0]["short_window"] = 99
    runner.config.stake = 1000.0
    saved = runner.save_data_snapshot(str(tmp_path))
    csv_path = Path(saved["data_path"])
    metadata = json.loads(
        Path(saved["metadata_path"]).read_text(encoding="utf-8")
    )
    digest = hashlib.sha256(csv_path.read_bytes()).hexdigest()

    assert digest == saved["sha256"] == metadata["sha256"]
    assert digest == result.attrs["data_sha256"]
    assert metadata["csv_filename"] == csv_path.name
    assert metadata["row_count"] == 200
    assert metadata["provider"] == "yfinance"
    assert metadata["provider_options"]["auto_adjust"] is True
    assert metadata["retrieved_at"].endswith("+00:00")
    assert metadata["requested_start"] == "2024-01-01"
    assert metadata["actual_start"] == "2024-01-01T00:00:00"
    run = metadata["runs"][0]
    assert run["param_grid"] == [{"short_window": 5, "long_window": 20}]
    assert run["execution_settings"]["stake"] == 50000.0
    assert run["outcome"]["succeeded"] == 1
    replay = SimpleMAStrategy(
        short_window=5,
        long_window=20,
        config=TradingConfig(**run["execution_settings"]),
    )
    replay.load_data(
        price_data=pd.read_csv(
            csv_path, parse_dates=["date"], float_precision="round_trip"
        )
    )
    replay.execute_trades()
    assert replay.calculate_metrics()["cumulative_return"] == pytest.approx(
        result.iloc[0]["total_return"]
    )
    assert len(provider[1]) == 1


@pytest.mark.usefixtures("provider")
def test_snapshot_filename_cannot_escape_output_directory(
    runner: Backtester, tmp_path: Path
) -> None:
    """Replace path separators in provider identifiers before exporting."""
    runner.ticker = "../../EXAMPLE"
    runner.run_backtest(SimpleMAStrategy, [{}])

    saved = runner.save_data_snapshot(str(tmp_path))

    assert Path(saved["data_path"]).parent == tmp_path
    assert Path(saved["metadata_path"]).parent == tmp_path


@pytest.mark.parametrize("empty_grid", [True, False])
def test_changed_request_cannot_reuse_old_snapshot_without_acquiring_data(
    runner: Backtester, provider: tuple, tmp_path: Path, empty_grid: bool
) -> None:
    """Discard stale data even when no strategy reaches the acquisition step."""

    class InvalidStrategy(TradingStrategy):
        """Reject construction before loading any prices."""

        def __init__(self, config: TradingConfig) -> None:
            raise ValueError("invalid strategy")

    runner.run_backtest(SimpleMAStrategy, [{}])
    runner.ticker = "SECOND"
    result = runner.run_backtest(InvalidStrategy, [] if empty_grid else [{}])

    assert "data_sha256" not in result.attrs
    assert runner.save_data_snapshot(str(tmp_path)) is None
    assert len(provider[1]) == 1
    assert result.attrs["failed"] == (0 if empty_grid else 1)
