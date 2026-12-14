"""Verify delayed exposure, transaction costs, and portfolio accounting."""

from typing import List, Optional

import numpy as np
import pandas as pd
import pytest

from base_strategy import TradingConfig, TradingStrategy
from performance import PerformanceAnalyzer


class PrescribedSignalStrategy(TradingStrategy):
    """Supply controlled target exposures independently of indicators."""

    def __init__(self, signals: List[float], config: TradingConfig) -> None:
        super().__init__(config)
        self.signals = signals

    def generate_signals(self) -> pd.Series:
        """Return the supplied exposure sequence on the loaded price index."""
        return pd.Series(self.signals, index=self.price_data.index)


def make_strategy(
    signals: List[float],
    prices: List[float],
    config: Optional[TradingConfig] = None,
) -> PrescribedSignalStrategy:
    """Load 200 deterministic daily prices for an execution scenario."""
    strategy = PrescribedSignalStrategy(
        signals,
        (
            config
            if config is not None
            else TradingConfig(
                initial_capital=1000.0, transaction_cost_bps=10.0
            )
        ),
    )
    strategy.load_data(
        price_data=pd.DataFrame(
            {
                "date": pd.date_range("2020-01-01", periods=200),
                "close": prices,
            }
        )
    )
    return strategy


def test_execution_delays_exposure_and_charges_reversals() -> None:
    """Apply previous-row exposure and charge two units for a reversal."""
    strategy = make_strategy(
        [0, 1, -1, 0] + [0] * 196,
        [100.0, 110.0, 121.0, 108.9] + [108.9] * 196,
    )

    strategy.execute_trades()

    portfolio = strategy.portfolio
    assert portfolio["position"].iloc[1:5].tolist() == [0, 1, -1, 0]
    # Entry: 10% - 0.1%; reversal: short gains 10% minus 0.2%; exit: -0.1%.
    assert portfolio["strategy_returns"].iloc[1:5].tolist() == pytest.approx(
        [0.0, 0.099, 0.098, -0.001]
    )
    expected_value = 1000.0 * 1.099 * 1.098 * 0.999
    assert portfolio["portfolio_value"].iloc[-1] == pytest.approx(
        expected_value
    )
    assert portfolio["strategy_returns"].iloc[5:].eq(0).all()


@pytest.mark.parametrize(
    "mode, stake, entry_value, final_value",
    [
        ("proportional", 1000.0, 999.0, 998.001),
        ("fixed_cash", 1000.0, 999.0, 998.0),
        ("proportional", 500.0, 999.5, 999.00025),
        ("fixed_cash", 500.0, 999.5, 999.0),
    ],
)
def test_unsigned_signals_charge_one_entry_and_one_exit_fee(
    mode: str,
    stake: float,
    entry_value: float,
    final_value: float,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Charge one exit unit for uint8 signals, without unsigned wraparound."""
    strategy = make_strategy(
        [0, 1, 0] + [0] * 197,
        [100.0] * 200,
        TradingConfig(
            initial_capital=1000.0,
            transaction_cost_bps=10.0,
            stake=stake,
            exposure_mode=mode,
        ),
    )
    signals = strategy.generate_signals().astype("uint8")
    original_signals = signals.copy(deep=True)
    monkeypatch.setattr(strategy, "generate_signals", lambda: signals)

    strategy.execute_trades()

    portfolio = strategy.portfolio
    assert portfolio["unit_position"].iloc[:4].tolist() == [0, 0, 1, 0]
    assert portfolio["unit_strategy_returns"].iloc[:4].tolist() == (
        pytest.approx([0.0, 0.0, -0.001, -0.001])
    )
    # Flat prices isolate fees. Full exposure compounds 1000 * .999 ** 2
    # or deducts two fixed $1 fees; half exposure uses .9995 or $0.50 fees.
    assert portfolio["portfolio_value"].iloc[:4].tolist() == pytest.approx(
        [1000.0, 1000.0, entry_value, final_value]
    )
    assert portfolio["strategy_returns"].iloc[4:].eq(0).all()
    assert portfolio["portfolio_value"].iloc[-1] == pytest.approx(final_value)
    pd.testing.assert_series_equal(signals, original_signals)
    pd.testing.assert_series_equal(
        portfolio["signal"], original_signals, check_names=False
    )


def test_execution_requires_loaded_prices() -> None:
    """Reject execution before input prices are available."""
    strategy = PrescribedSignalStrategy([], TradingConfig())

    with pytest.raises(ValueError, match="No price data loaded"):
        strategy.execute_trades()


def test_initial_portfolio_value_equals_starting_cash() -> None:
    """Require initial equity to represent starting capital before trading."""
    strategy = make_strategy([0] * 200, [100.0] * 200)

    strategy.execute_trades()

    assert strategy.portfolio["portfolio_value"].iloc[0] == 1000.0


@pytest.mark.parametrize("direction", [1, -1])
def test_initial_nonzero_exposure_pays_entry_cost(direction: int) -> None:
    """Charge an entry fee when the first signal becomes an active position."""
    strategy = make_strategy([direction] * 200, [100.0] * 200)

    strategy.execute_trades()

    assert strategy.portfolio["strategy_returns"].iloc[1] == pytest.approx(
        -0.001
    )
    assert strategy.portfolio["position"].iloc[1] == direction
    assert strategy.portfolio["strategy_returns"].iloc[2:].eq(0).all()
    assert strategy.portfolio["portfolio_value"].iloc[-1] == pytest.approx(
        999.0
    )


@pytest.mark.parametrize("direction", [0, 1, -1])
def test_initial_row_has_finite_flat_accounting(direction: int) -> None:
    """Start every strategy with zero exposure and returns before trading."""
    strategy = make_strategy([direction] * 200, [100.0] * 200)

    strategy.execute_trades()

    initial_row = strategy.portfolio.iloc[0]
    assert initial_row.notna().all()
    assert initial_row["position"] == 0.0
    assert initial_row["market_returns"] == 0.0
    assert initial_row["strategy_returns"] == 0.0
    assert initial_row["portfolio_value"] == 1000.0


def test_flat_strategy_preserves_capital_despite_market_changes() -> None:
    """Apply no fees or exposure when all requested positions are flat."""
    strategy = make_strategy([0] * 200, [100.0 + index for index in range(200)])

    strategy.execute_trades()

    assert strategy.portfolio["position"].eq(0).all()
    assert strategy.portfolio["strategy_returns"].eq(0).all()
    assert strategy.portfolio["portfolio_value"].eq(1000.0).all()


@pytest.mark.parametrize(
    "stake, positions, returns, final_value",
    [
        (0.0, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], 1000.0),
        (
            500.0,
            [0.5, -0.5, 0.0],
            [0.0495, 0.049, -0.0005],
            1000.0 * 1.0495 * 1.049 * 0.9995,
        ),
        (
            1000.0,
            [1.0, -1.0, 0.0],
            [0.099, 0.098, -0.001],
            1000.0 * 1.099 * 1.098 * 0.999,
        ),
    ],
)
def test_stake_scales_exposure_costs_and_compounded_equity(
    stake: float,
    positions: List[float],
    returns: List[float],
    final_value: float,
) -> None:
    """Apply a constant allocation fraction to returns before compounding."""
    strategy = make_strategy(
        [0, 1, -1, 0] + [0] * 196,
        [100.0, 110.0, 121.0, 108.9] + [108.9] * 196,
        TradingConfig(
            initial_capital=1000.0, transaction_cost_bps=10.0, stake=stake
        ),
    )

    strategy.execute_trades()

    portfolio = strategy.portfolio
    assert portfolio.notna().all().all()
    assert portfolio["unit_position"].iloc[2:5].tolist() == [1, -1, 0]
    assert portfolio["unit_strategy_returns"].iloc[2:5].tolist() == (
        pytest.approx([0.099, 0.098, -0.001])
    )
    assert portfolio["position"].iloc[2:5].tolist() == pytest.approx(positions)
    assert portfolio["strategy_returns"].iloc[2:5].tolist() == pytest.approx(
        returns
    )
    assert portfolio["portfolio_value"].iloc[-1] == pytest.approx(final_value)


def test_fractional_signals_charge_proportional_turnover() -> None:
    """Accept fractional exposures and charge only the exposure changed."""
    strategy = make_strategy([0.5, -0.25, 0.0] + [0.0] * 197, [100.0] * 200)

    strategy.execute_trades()

    assert strategy.portfolio["position"].iloc[:4].tolist() == [
        0.0,
        0.5,
        -0.25,
        0.0,
    ]
    assert strategy.portfolio["strategy_returns"].iloc[:4].tolist() == (
        pytest.approx([0.0, -0.0005, -0.00075, -0.00025])
    )


@pytest.mark.parametrize(
    "field, value",
    [
        ("initial_capital", 0.0),
        ("initial_capital", -1.0),
        ("initial_capital", float("inf")),
        ("initial_capital", float("nan")),
        ("stake", -1.0),
        ("stake", 1001.0),
        ("stake", float("inf")),
        ("stake", float("nan")),
        ("transaction_cost_bps", -1.0),
        ("transaction_cost_bps", float("inf")),
        ("transaction_cost_bps", float("nan")),
        ("risk_free_rate", float("inf")),
        ("risk_free_rate", float("nan")),
    ],
)
def test_invalid_accounting_config_is_rejected(
    field: str, value: float
) -> None:
    """Reject nonfinite amounts and unsupported capital or allocation bounds."""
    parameters = {"initial_capital": 1000.0, field: value}

    with pytest.raises(ValueError):
        TradingConfig(**parameters)


def test_execution_revalidates_mutated_config() -> None:
    """Prevent a later config mutation from bypassing allocation validation."""
    strategy = make_strategy([1] * 200, [100.0] * 200)
    strategy.config.stake = -1.0

    with pytest.raises(ValueError):
        strategy.execute_trades()


@pytest.mark.parametrize("signal", [float("nan"), float("inf"), -1.1, 1.1])
def test_execution_rejects_invalid_signals(signal: float) -> None:
    """Reject missing, infinite, or leveraged signal values."""
    strategy = make_strategy([signal] + [0.0] * 199, [100.0] * 200)

    with pytest.raises(ValueError):
        strategy.execute_trades()


def test_execution_rejects_misaligned_signal_index(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject an index that would silently misalign exposure to prices."""
    strategy = make_strategy([1] * 200, [100.0] * 200)
    monkeypatch.setattr(
        strategy, "generate_signals", lambda: pd.Series([1] * 200)
    )

    with pytest.raises(ValueError):
        strategy.execute_trades()


@pytest.mark.parametrize("price", [0.0, -1.0, float("nan"), float("inf")])
def test_execution_rejects_invalid_prices_after_loading(price: float) -> None:
    """Recheck prices so mutations cannot introduce invalid execution inputs."""
    strategy = make_strategy([1] * 200, [100.0] * 200)
    strategy.price_data.iloc[
        10, strategy.price_data.columns.get_loc("close")
    ] = price

    with pytest.raises(ValueError):
        strategy.execute_trades()


def test_execution_rejects_losses_beyond_total_equity() -> None:
    """Reject short losses beyond 100% before compounding negative cash."""
    strategy = make_strategy([-1] * 200, [100.0] + [250.0] * 199)

    with pytest.raises(ValueError):
        strategy.execute_trades()


def test_execution_rejects_nonfinite_equity() -> None:
    """Reject equity overflow even with finite initial capital and prices."""
    strategy = make_strategy(
        [1] * 200,
        [100.0] + [200.0] * 199,
        TradingConfig(initial_capital=1e308, transaction_cost_bps=0.0),
    )

    with np.errstate(over="ignore", invalid="ignore"):
        with pytest.raises(ValueError):
            strategy.execute_trades()


def test_direct_metrics_match_analyzer_for_allocated_portfolio() -> None:
    """Use identical returns and risk-free rates in both metric APIs."""
    strategy = make_strategy(
        [0, 1, -1, 0] + [0] * 196,
        [100.0, 110.0, 121.0, 108.9] + [108.9] * 196,
        TradingConfig(
            initial_capital=1000.0,
            transaction_cost_bps=10.0,
            stake=500.0,
            risk_free_rate=0.07,
        ),
    )
    strategy.execute_trades()
    analyzer = PerformanceAnalyzer(
        initial_cash=1000.0,
        stake=500.0,
        commission=0.001,
        risk_free_rate=0.07,
    )

    direct = strategy.calculate_metrics()
    analyzed = analyzer.analyze(strategy.portfolio)

    assert set(direct) == {
        "cumulative_return",
        "annual_return",
        "sharpe_ratio",
        "max_drawdown",
        "volatility",
    }
    assert direct["cumulative_return"] == pytest.approx(
        analyzed["total_return"]
    )
    for metric in (
        "annual_return",
        "sharpe_ratio",
        "max_drawdown",
        "volatility",
    ):
        assert direct[metric] == pytest.approx(analyzed[metric])
    assert strategy.metrics == direct


@pytest.mark.parametrize("target", ["price", "signal"])
def test_nullable_missing_values_cannot_skip_execution_validation(
    target: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reject nullable NA on the last row, even though it is not executed."""
    strategy = make_strategy([1] * 200, [100.0] * 200)
    if target == "price":
        strategy.price_data["close"] = strategy.price_data["close"].astype(
            "Float64"
        )
        strategy.price_data.iloc[-1, 0] = pd.NA
    else:
        signals = pd.Series(
            [1.0] * 199 + [pd.NA],
            index=strategy.price_data.index,
            dtype="Float64",
        )
        monkeypatch.setattr(strategy, "generate_signals", lambda: signals)

    with pytest.raises(ValueError):
        strategy.execute_trades()


@pytest.mark.parametrize("mode", ["proportional", "fixed_cash"])
@pytest.mark.parametrize("source_stake", [0.0, 500.0, 1000.0])
def test_stake_comparisons_match_fresh_execution(
    source_stake: float, mode: str
) -> None:
    """Reallocation must match rerunning trades, including proportional fees."""
    signals = [0, 1, -1, 0] + [0] * 196
    prices = [100.0, 110.0, 121.0, 108.9] + [108.9] * 196
    source = make_strategy(
        signals,
        prices,
        TradingConfig(
            initial_capital=1000,
            stake=source_stake,
            transaction_cost_bps=10,
            exposure_mode=mode,
        ),
    )
    source.execute_trades()
    analyzer = PerformanceAnalyzer(
        initial_cash=1000,
        stake=source_stake,
        commission=0.001,
        optional_metrics=[
            "sortino_ratio",
            "win_ratio",
            "avg_trade_return",
            "calmar_ratio",
        ],
    )

    comparisons = analyzer.compare_stakes(source.portfolio, [0, 500, 1000])

    for target in [0, 500, 1000]:
        rerun = make_strategy(
            signals,
            prices,
            TradingConfig(
                initial_capital=1000,
                stake=target,
                transaction_cost_bps=10,
                exposure_mode=mode,
            ),
        )
        rerun.execute_trades()
        expected = analyzer.analyze(rerun.portfolio)
        observed = comparisons.loc[comparisons["stake"] == target].iloc[0]
        assert observed.drop("stake").to_dict() == pytest.approx(expected)


@pytest.mark.parametrize("mode", ["invalid", "", "Fixed Cash", None])
def test_unknown_exposure_modes_are_rejected(mode: str) -> None:
    """Catch misspelled exposure settings before any simulation runs."""
    with pytest.raises(ValueError, match="exposure_mode"):
        TradingConfig(exposure_mode=mode)


def test_default_exposure_mode_matches_explicit_proportional() -> None:
    """Existing callers retain identical compounding without a new argument."""
    signals = [1, 1, 0] + [0] * 197
    prices = [100.0, 120.0] + [108.0] * 198
    default = make_strategy(
        signals, prices, TradingConfig(initial_capital=1000, stake=500)
    )
    explicit = make_strategy(
        signals,
        prices,
        TradingConfig(
            initial_capital=1000, stake=500, exposure_mode="proportional"
        ),
    )
    default.execute_trades()
    explicit.execute_trades()
    pd.testing.assert_frame_equal(default.portfolio, explicit.portfolio)
