"""Independent decision and execution oracles for the worked event strategy."""

from typing import Union

import pandas as pd
import pytest
from test_event_strategy import INVALID_SCALARS
from test_native_stops import ohlc

from backtester import Backtester
from data_models import OHLCVBar
from event_execution import EventEngine
from event_strategy import (
    CashTarget,
    EntryRelativeStop,
    EventConfig,
    ExecutionMode,
    ExposureTarget,
    RebalancePolicy,
    StopActivationPolicy,
    StopConflictPolicy,
    StopRebasePolicy,
    StrategyDecision,
)
from strategies.mean_reversion_strategy import MeanReversionWithStopLoss
from trading_ledger import ExecutionPhase, FillLedger, RecordKind


@pytest.mark.parametrize("lookback", [True, False, 1, 0, -2, 2.5, "20", None])
def test_invalid_lookback(lookback: object) -> None:
    """A window requires at least two closes and cannot silently coerce input."""
    with pytest.raises(ValueError, match="lookback"):
        MeanReversionWithStopLoss(lookback=lookback)


@pytest.mark.parametrize("name", ["entry_threshold", "stop_distance"])
@pytest.mark.parametrize("value", INVALID_SCALARS + [-1, 0, 1, 1.1])
def test_invalid_fractions(name: str, value: object) -> None:
    """Both fractions reject boolean/nonfinite input and either endpoint."""
    with pytest.raises(ValueError):
        MeanReversionWithStopLoss(**{name: value})


@pytest.mark.parametrize(
    "target",
    [CashTarget(0), CashTarget(-1), ExposureTarget(0), ExposureTarget(-1)],
)
def test_nonpositive_entry_target(
    target: Union[ExposureTarget, CashTarget],
) -> None:
    """A long-only entry must request a strictly positive typed target."""
    with pytest.raises(ValueError, match="positive"):
        MeanReversionWithStopLoss(entry_target=target)


@pytest.mark.parametrize("target", [None, 0.5, {}, "500"])
def test_untyped_entry_target(target: object) -> None:
    """Preserve the shared typed sizing contract instead of inferring units."""
    with pytest.raises(TypeError, match="target"):
        MeanReversionWithStopLoss(entry_target=target)


def test_warmup_current_close_and_defaults() -> None:
    """19 closes100 then97 gives SMA99.85 and a first protected half entry."""
    strategy = MeanReversionWithStopLoss()
    ledger = FillLedger(strategy.config)
    dates = pd.date_range("2024-01-01", periods=20)
    for date in dates[:-1]:
        assert (
            strategy.on_bar(OHLCVBar(date, 100), ledger.snapshot(date, 100))
            is None
        )
    assert strategy.on_bar(
        OHLCVBar(dates[-1], 97), ledger.snapshot(dates[-1], 97)
    ) == StrategyDecision(ExposureTarget(0.5), EntryRelativeStop(0.05))
    assert strategy.config == EventConfig()


def test_strict_entry_equality_and_rolling_eviction() -> None:
    """[125,75] at 25% is equality; evict125 before assessing [75,60]."""
    strategy = MeanReversionWithStopLoss(lookback=2, entry_threshold=0.25)
    ledger = FillLedger(strategy.config)
    dates = pd.date_range("2024-01-01", periods=4)
    decisions = [
        strategy.on_bar(OHLCVBar(date, close), ledger.snapshot(date, close))
        for date, close in zip(dates, [125, 75, 60, 30])
    ]
    assert decisions == [
        None,
        None,
        None,
        StrategyDecision(ExposureTarget(0.5), EntryRelativeStop(0.05)),
    ]


def test_mean_equality_exits_and_other_long_closes_hold() -> None:
    """After [100,90], another90 equals the rolling mean and requests flat."""
    strategy = MeanReversionWithStopLoss(lookback=2)
    ledger = FillLedger(strategy.config)
    dates = pd.date_range("2024-01-01", periods=3)
    ledger.fill(1, 100, timestamp=dates[0])
    decisions = [
        strategy.on_bar(OHLCVBar(date, close), ledger.snapshot(date, close))
        for date, close in zip(dates, [100, 90, 90])
    ]
    assert decisions == [None, None, StrategyDecision(ExposureTarget(0))]


@pytest.mark.parametrize("target", [ExposureTarget(0.5), CashTarget(500)])
def test_next_open_mean_exit_and_fill_relative_stop(
    target: Union[ExposureTarget, CashTarget],
) -> None:
    """Fill98, stop93.1, exit101: equity1015.30612245 with no signal-close fill."""
    config = EventConfig(initial_capital=1000, transaction_cost_bps=0)
    engine = EventEngine(config)
    data = ohlc([(100,) * 4] * 19 + [(97,) * 4, (98, 101, 97, 100), (101,) * 4])
    portfolio = engine.run(
        MeanReversionWithStopLoss(config=config, entry_target=target), data
    )
    fills = [record for record in engine.journal if record.fill]
    decisions = [record for record in engine.journal if record.decision]
    assert [record.location.timestamp for record in decisions] == list(
        data.index[19:21]
    )
    assert [record.location.timestamp for record in fills] == list(
        data.index[20:22]
    )
    assert [record.fill.price for record in fills] == [98, 101]
    assert [record.fill.quantity for record in fills] == pytest.approx(
        [500 / 98, -500 / 98]
    )
    assert portfolio.quantity.iloc[:20].tolist() == [0] * 20
    assert portfolio.cash.iloc[20] == 500
    assert portfolio.portfolio_value.iloc[-1] == pytest.approx(
        1015.3061224489796
    )
    assert fills[-1].context_before.active_stop.price == pytest.approx(93.1)
    assert portfolio.quantity.iloc[-1] == 0


@pytest.mark.parametrize(
    "exit_bar, price, equity, phase",
    [
        ((98, 100, 92, 100), 93.1, 975, ExecutionPhase.INTRABAR),
        ((90, 100, 89, 100), 90, 959.1836734693877, ExecutionPhase.OPENING),
    ],
)
def test_stops_clear_stale_targets(
    exit_bar: tuple, price: float, equity: float, phase: ExecutionPhase
) -> None:
    """A stopped position stays flat on a nonqualifying close despite EVERY_BAR."""
    config = EventConfig(initial_capital=1000, transaction_cost_bps=0)
    engine = EventEngine(config)
    data = ohlc(
        [(100,) * 4] * 19 + [(97,) * 4, (98, 98, 96, 97), exit_bar, (100,) * 4]
    )
    portfolio = engine.run(MeanReversionWithStopLoss(config=config), data)
    fills = [record for record in engine.journal if record.fill]
    assert [record.fill.price for record in fills] == pytest.approx([98, price])
    assert fills[-1].location.phase is phase
    assert fills[-1].context_before.active_stop.price == pytest.approx(93.1)
    assert portfolio.portfolio_value.iloc[-1] == pytest.approx(equity)
    assert portfolio.quantity.iloc[-2:].tolist() == [0, 0]
    assert engine.journal[-1].context_after.active_target is None
    assert engine.journal[-1].context_after.pending_target is None
    assert len([record for record in engine.journal if record.decision]) == 1


def test_entry_bar_stop_then_fresh_decision_reenters_next_open() -> None:
    """Entry98 stops93.1 before close94 can request a new entry at next open96."""
    config = EventConfig(initial_capital=1000, transaction_cost_bps=0)
    engine = EventEngine(config)
    data = ohlc(
        [(100,) * 4] * 19 + [(97,) * 4, (98, 99, 92, 94), (96, 97, 95, 96)]
    )
    portfolio = engine.run(MeanReversionWithStopLoss(config=config), data)
    fills = [record for record in engine.journal if record.fill]
    assert [record.fill.price for record in fills] == pytest.approx(
        [98, 93.1, 96]
    )
    assert [record.location.timestamp for record in fills] == [
        data.index[20],
        data.index[20],
        data.index[21],
    ]
    assert portfolio.portfolio_value.iloc[20] == 975
    assert portfolio.quantity.iloc[-1] == pytest.approx(487.5 / 96)
    assert (
        fills[1].context_before.active_stop.stop_id
        != engine.journal[-1].context_after.active_stop.stop_id
    )


@pytest.mark.parametrize(
    "entry_close, last_bar, exit_price, equity, fees",
    [
        (100, (101,) * 4, 101, 1014.2908163265306, 1.0153061224489797),
        (97, (98, 100, 92, 100), 93.1, 974.025, 0.975),
    ],
)
def test_normal_and_stop_exits_charge_each_fill_once(
    entry_close: float,
    last_bar: tuple,
    exit_price: float,
    equity: float,
    fees: float,
) -> None:
    """500 cash entry costs0.5; exit costs0.51530612 or0.475 at10bps."""
    config = EventConfig(initial_capital=1000, transaction_cost_bps=10)
    engine = EventEngine(config)
    data = ohlc(
        [(100,) * 4] * 19 + [(97,) * 4, (98, 100, 97, entry_close), last_bar]
    )
    portfolio = engine.run(
        MeanReversionWithStopLoss(config=config, entry_target=CashTarget(500)),
        data,
    )
    fills = [record.fill for record in engine.journal if record.fill]
    assert [fill.price for fill in fills] == pytest.approx([98, exit_price])
    assert fills[0].fee == 0.5
    assert sum(fill.fee for fill in fills) == pytest.approx(fees)
    assert portfolio.fees.iloc[-1] == pytest.approx(fees)
    assert portfolio.portfolio_value.iloc[-1] == pytest.approx(equity)


def test_current_close_participates_in_entry_mean() -> None:
    """[100,80] has mean90, so80 is above the 15% entry boundary76.5."""
    strategy = MeanReversionWithStopLoss(lookback=2, entry_threshold=0.15)
    engine = EventEngine(EventConfig())
    engine.run(strategy, ohlc([(100,) * 4, (80,) * 4]))
    assert not any(record.decision for record in engine.journal)


@pytest.mark.parametrize("rebalance", list(RebalancePolicy))
@pytest.mark.parametrize("rebase", list(StopRebasePolicy))
def test_holding_retains_stop_identity_and_engine_rebalancing(
    rebalance: RebalancePolicy, rebase: StopRebasePolicy
) -> None:
    """480 cash buys5@96; automatic addition at90 can rebase76.8 to76.5."""
    config = EventConfig(
        initial_capital=1000,
        transaction_cost_bps=0,
        rebalance_policy=rebalance,
        stop_rebase_policy=rebase,
    )
    engine = EventEngine(config)
    portfolio = engine.run(
        MeanReversionWithStopLoss(
            config=config, entry_target=CashTarget(480), stop_distance=0.2
        ),
        ohlc([(100,) * 4] * 19 + [(97,) * 4, (96,) * 4, (90,) * 4]),
    )
    decisions = [record for record in engine.journal if record.decision]
    fills = [record for record in engine.journal if record.fill]
    assert len(decisions) == 1
    assert fills[0].fill.quantity == 5
    stop = engine.journal[-1].context_after.active_stop
    created = next(
        record
        for record in engine.journal
        if record.context_after.active_stop is not None
    )
    assert stop.stop_id == created.context_after.active_stop.stop_id
    assert stop.decision_id == decisions[0].record_id
    assert len(fills) == (2 if rebalance is RebalancePolicy.EVERY_BAR else 1)
    assert portfolio.quantity.iloc[-1] == pytest.approx(
        16 / 3 if rebalance is RebalancePolicy.EVERY_BAR else 5
    )
    expected_price = (
        76.5
        if rebalance is RebalancePolicy.EVERY_BAR
        and rebase is StopRebasePolicy.RECALCULATE_ON_ADDITION
        else 76.8
    )
    assert stop.price == pytest.approx(expected_price)
    assert portfolio.portfolio_value.iloc[-1] == 970


def test_future_prices_do_not_change_prior_decisions_or_fills() -> None:
    """Only delivered bars drive the indicator, target and protection history."""
    config = EventConfig(initial_capital=1000, transaction_cost_bps=0)
    prefix = [(100,) * 4] * 19 + [(97,) * 4, (98, 98, 96, 97)]
    engines = [EventEngine(config), EventEngine(config)]
    frames = [
        engine.run(
            MeanReversionWithStopLoss(config=config), ohlc(prefix + [future])
        )
        for engine, future in zip(engines, [(100,) * 4, (90,) * 4])
    ]
    pd.testing.assert_frame_equal(frames[0].iloc[:-1], frames[1].iloc[:-1])
    cutoff = frames[0].index[-1]
    assert [r for r in engines[0].journal if r.location.timestamp < cutoff] == [
        r for r in engines[1].journal if r.location.timestamp < cutoff
    ]
    assert frames[0].quantity.iloc[-1] > 0
    assert frames[1].quantity.iloc[-1] == 0


def test_final_exit_decision_does_not_force_liquidation() -> None:
    """The final close100 requests exit but the last held units remain marked."""
    config = EventConfig(initial_capital=1000, transaction_cost_bps=0)
    engine = EventEngine(config)
    portfolio = engine.run(
        MeanReversionWithStopLoss(config=config),
        ohlc([(100,) * 4] * 19 + [(97,) * 4, (98, 100, 97, 100)]),
    )
    assert portfolio.quantity.iloc[-1] == pytest.approx(500 / 98)
    assert portfolio.portfolio_value.iloc[-1] == pytest.approx(
        1010.204081632653
    )
    assert engine.journal[-1].kind is RecordKind.UNFILLED
    assert engine.journal[
        -1
    ].context_after.pending_target.target == ExposureTarget(0)
    assert engine.journal[-1].context_after.active_stop.price == pytest.approx(
        93.1
    )


@pytest.mark.parametrize("target", [ExposureTarget(0.5), CashTarget(500)])
def test_repeated_public_grids_isolate_indicator_and_protection(
    target: Union[ExposureTarget, CashTarget],
) -> None:
    """20 bars enters but21 never enters; repeated runs retain exact journals."""
    data = ohlc(
        [(100,) * 4] * 19
        + [(97,) * 4, (98, 100, 97, 100), (101,) * 4]
        + [(100,) * 4] * 178
    ).reset_index()
    runner = Backtester(
        price_data=data, initial_cash=1000, stake=0, commission=0
    )
    results, portfolios, journals = [], [], []
    for _ in range(2):
        results.append(
            runner.run_backtest(
                MeanReversionWithStopLoss,
                [
                    {"lookback": window, "entry_target": target}
                    for window in (20, 21, 20)
                ],
                execution_mode=ExecutionMode.ON_BAR,
            )
        )
        portfolios.append(runner.run_portfolios)
        journals.append(runner.run_journals)
    for result, frames, records in zip(results, portfolios, journals):
        assert result.attrs["succeeded"] == 3
        assert result.attrs["failed"] == 0
        assert [
            frame.portfolio_value.iloc[-1] for frame in frames
        ] == pytest.approx([1015.3061224489796, 1000, 1015.3061224489796])
        assert records[0] == records[2]
        assert not any(record.decision for record in records[1])
    assert journals[0] == journals[1]
    pd.testing.assert_frame_equal(results[0], results[1])
    pd.testing.assert_frame_equal(
        data,
        ohlc(
            [(100,) * 4] * 19
            + [(97,) * 4, (98, 100, 97, 100), (101,) * 4]
            + [(100,) * 4] * 178
        ).reset_index(),
    )


@pytest.mark.parametrize("activation", list(StopActivationPolicy))
@pytest.mark.parametrize("conflict", list(StopConflictPolicy))
def test_public_policy_overrides_reach_native_engine(
    activation: StopActivationPolicy, conflict: StopConflictPolicy
) -> None:
    """AFTER_FILL stops at93.1; NEXT_BAR delays protection until the gap90."""
    data = ohlc(
        [(100,) * 4] * 19
        + [(97,) * 4, (98, 100, 92, 100), (90, 100, 89, 100)]
        + [(100,) * 4] * 178
    ).reset_index()
    runner = Backtester(
        price_data=data, initial_cash=1000, stake=0, commission=0
    )
    result = runner.run_backtest(
        MeanReversionWithStopLoss,
        [{}],
        execution_mode=ExecutionMode.ON_BAR,
        rebalance_policy=RebalancePolicy.ON_DECISION,
        stop_activation_policy=activation,
        stop_conflict_policy=conflict,
        stop_rebase_policy=StopRebasePolicy.RECALCULATE_ON_ADDITION,
    )
    assert result.attrs["succeeded"] == 1
    journal = runner.run_journals[0]
    assert [r.fill.price for r in journal if r.fill] == pytest.approx(
        [98, 93.1 if activation is StopActivationPolicy.AFTER_FILL else 90]
    )
    assert journal[0].config == EventConfig(
        initial_capital=1000,
        transaction_cost_bps=0,
        rebalance_policy=RebalancePolicy.ON_DECISION,
        stop_activation_policy=activation,
        stop_conflict_policy=conflict,
        stop_rebase_policy=StopRebasePolicy.RECALCULATE_ON_ADDITION,
    )


def test_cash_target_funding_remains_engine_owned() -> None:
    """An affordable-looking1000 target plus entry fee cannot borrow or clip."""
    config = EventConfig(initial_capital=1000, transaction_cost_bps=10)
    engine = EventEngine(config)
    with pytest.raises(ValueError, match="Cash target exceeds post-fee equity"):
        engine.run(
            MeanReversionWithStopLoss(
                config=config, entry_target=CashTarget(1000)
            ),
            ohlc([(100,) * 4] * 19 + [(97,) * 4, (98,) * 4]),
        )
    assert not any(record.fill for record in engine.journal)
    assert engine.journal[-1].kind is RecordKind.REJECTION
    assert engine.journal[-1].after.cash == 1000
    assert engine.journal[-1].after.fees == 0
