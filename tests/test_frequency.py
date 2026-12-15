"""Verify frequency propagation, accounting parity, and snapshot provenance."""

import hashlib
import json
import math
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from typing import Optional

import pandas as pd
import pytest

from backtester import Backtester
from base_strategy import TradingConfig, TradingStrategy
from data_models import DataMetadata, Instrument
from performance import PerformanceAnalyzer


class HoldingStrategy(TradingStrategy):
    """Keep unit long exposure after the initial delayed observation."""

    def generate_signals(self) -> pd.Series:
        """Return constant signals to isolate annualization from indicators."""
        return pd.Series(1.0, index=self.price_data.index)


@pytest.fixture(name="frequency_prices")
def make_frequency_prices() -> pd.DataFrame:
    """Two moves and 197 flat rows give independent closed-form expectations."""
    return pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=200, freq="5min"),
            "close": [100, 120] + [108] * 198,
        }
    )


@pytest.mark.parametrize("mode", ["proportional", "fixed_cash"])
def test_frequency_propagates_without_changing_accounting(
    frequency_prices: pd.DataFrame, mode: str
) -> None:
    """Share one factor across strategy, analyzer, grid, and stake scenarios."""
    config = TradingConfig(
        initial_capital=100,
        stake=50,
        transaction_cost_bps=10,
        exposure_mode=mode,
        periods_per_year=19656,
    )
    metadata = DataMetadata(interval="5m")
    instrument = Instrument("EXAMPLE")
    strategy = HoldingStrategy(config)
    strategy.load_data(
        price_data=frequency_prices, metadata=metadata, instrument=instrument
    )
    strategy.execute_trades()
    portfolio = strategy.portfolio.copy(deep=True)
    analyzer = PerformanceAnalyzer(
        100, 50, 0.001, ["sortino_ratio", "calmar_ratio"]
    )
    actual = analyzer.analyze(portfolio)
    # Entry fee reduces the first unit gain from .2 to .199. Half stake
    # earns .0995 initially, then -.05 (proportional) or -5/109.95 (cash).
    second = -0.05 if mode == "proportional" else -5 / 109.95
    ending = 104.4525 if mode == "proportional" else 104.95
    mean = (0.0995 + second) / 200
    variance = (0.0995**2 + second**2 - 200 * mean**2) / 199
    expected = {
        "total_return": ending / 100 - 1,
        "annual_return": mean * 19656,
        "volatility": math.sqrt(variance * 19656),
        "sharpe_ratio": (mean * 19656 - 0.02) / math.sqrt(variance * 19656),
        "max_drawdown": second,
        "sortino_ratio": 0,
        "calmar_ratio": mean * 19656 / abs(second),
    }
    assert actual == pytest.approx(expected)
    assert portfolio["portfolio_value"].tolist() == pytest.approx(
        [100, 109.95] + [ending] * 198
    )
    assert portfolio["unit_strategy_returns"].tolist() == pytest.approx(
        [0, 0.199, -0.1] + [0] * 197
    )
    direct = strategy.calculate_metrics()
    assert direct["cumulative_return"] == pytest.approx(
        expected["total_return"]
    )
    for name in ("annual_return", "volatility", "sharpe_ratio", "max_drawdown"):
        assert direct[name] == pytest.approx(expected[name])
    runner = Backtester(
        initial_cash=100,
        stake=50,
        commission=0.001,
        exposure_mode=mode,
        price_data=frequency_prices,
        metadata=metadata,
        instrument=instrument,
        periods_per_year=19656,
        optional_metrics=["sortino_ratio", "calmar_ratio"],
    )
    grid = runner.run_backtest(HoldingStrategy, [{}])
    assert grid.attrs["succeeded"] == 1
    assert list(grid) == [
        "total_return",
        "annual_return",
        "sharpe_ratio",
        "max_drawdown",
        "sortino_ratio",
        "calmar_ratio",
    ]
    assert grid.iloc[0].to_dict() == pytest.approx(
        {name: expected[name] for name in grid}
    )
    comparison = analyzer.compare_stakes(portfolio, [0, 50])
    assert comparison.iloc[0]["annual_return"] == 0
    assert comparison.iloc[1].drop("stake").to_dict() == pytest.approx(expected)
    assert strategy.metadata == metadata
    assert strategy.instrument == instrument
    assert config.periods_per_year == 19656
    pd.testing.assert_frame_equal(strategy.portfolio, portfolio)


@pytest.mark.parametrize("mode", ["proportional", "fixed_cash"])
def test_explicit_252_matches_legacy_and_preserves_portfolio(
    frequency_prices: pd.DataFrame, mode: str
) -> None:
    """Omitted and explicit daily assumptions preserve old numeric behavior."""
    portfolios = []
    metrics = []
    for factor in (None, 252):
        strategy = HoldingStrategy(
            TradingConfig(
                initial_capital=100,
                stake=50,
                transaction_cost_bps=10,
                exposure_mode=mode,
                periods_per_year=factor,
            )
        )
        strategy.load_data(price_data=frequency_prices)
        strategy.execute_trades()
        metrics.append(strategy.calculate_metrics())
        portfolios.append(strategy.portfolio)
    assert metrics[0] == metrics[1]
    assert portfolios[0].attrs["analysis_settings"] == {
        "periods_per_year": 252,
        "interval": None,
        "annualization_legacy_default": True,
    }
    assert (
        portfolios[1].attrs["analysis_settings"]["annualization_legacy_default"]
        is False
    )
    # Metadata origin intentionally differs; every accounting column is equal.
    for portfolio in portfolios:
        portfolio.attrs.clear()
    pd.testing.assert_frame_equal(portfolios[0], portfolios[1])


@pytest.mark.parametrize("interval", ["5m", "weekly", "unrecognized"])
def test_strategy_and_grid_reject_undeclared_nondaily_factor(
    frequency_prices: pd.DataFrame, interval: str
) -> None:
    """Require explicit assumptions in direct execution and grid analysis."""
    metadata = DataMetadata(interval=interval)
    strategy = HoldingStrategy()
    strategy.load_data(price_data=frequency_prices, metadata=metadata)
    with pytest.raises(ValueError, match="periods_per_year"):
        strategy.execute_trades()
    runner = Backtester(price_data=frequency_prices, metadata=metadata)
    result = runner.run_backtest(HoldingStrategy, [{}])
    assert result.attrs["failed"] == 1
    assert "periods_per_year" in result.attrs["failures"][0]["error"]


@pytest.mark.parametrize(
    "factor,interval,legacy",
    [
        (None, None, True),
        (None, "daily", True),
        (252, "1d", False),
        (52, "weekly", False),
    ],
)
def test_snapshot_frequency_settings_reconstruct_analysis(
    frequency_prices: pd.DataFrame,
    tmp_path: Path,
    factor: Optional[float],
    interval: Optional[str],
    legacy: bool,
) -> None:
    """Save effective assumptions and origin without changing exact CSV bytes."""
    metadata = DataMetadata(interval=interval, source="synthetic")
    original = frequency_prices.copy(deep=True)
    runner = Backtester(
        price_data=frequency_prices,
        metadata=metadata,
        periods_per_year=factor,
        initial_cash=100,
        stake=50,
        optional_metrics=["sortino_ratio", "calmar_ratio"],
    )
    config = asdict(runner.config)
    result = runner.run_backtest(HoldingStrategy, [{}])
    saved = runner.save_data_snapshot(str(tmp_path))
    payload = json.loads(
        Path(saved["metadata_path"]).read_text(encoding="utf-8")
    )
    settings = payload["runs"][0]["analysis_settings"]
    assert settings["periods_per_year"] == (252 if factor is None else factor)
    assert settings["interval"] == interval
    assert settings["annualization_legacy_default"] is legacy
    csv_bytes = Path(saved["data_path"]).read_bytes()
    assert hashlib.sha256(csv_bytes).hexdigest() == saved["sha256"]
    assert csv_bytes == frequency_prices.to_csv(
        index=False, lineterminator="\n", float_format="%.17g"
    ).encode("utf-8")
    replay = HoldingStrategy(
        TradingConfig(**payload["runs"][0]["execution_settings"])
    )
    replay.load_data(
        price_data=pd.read_csv(
            saved["data_path"],
            parse_dates=["date"],
            float_precision="round_trip",
        ),
        metadata=DataMetadata(**payload["metadata"]),
    )
    replay.execute_trades()
    replay.portfolio.attrs["analysis_settings"] = deepcopy(settings)
    analyzer = PerformanceAnalyzer(
        settings["initial_capital"],
        50,
        0.001,
        settings["optional_metrics"],
        risk_free_rate=settings["risk_free_rate"],
    )
    metrics = analyzer.analyze(replay.portfolio)
    assert {name: metrics[name] for name in result} == pytest.approx(
        result.iloc[0].to_dict()
    )
    assert asdict(runner.config) == config
    assert runner.metadata == metadata
    pd.testing.assert_frame_equal(frequency_prices, original)
