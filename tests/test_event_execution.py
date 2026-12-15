"""Independent next-open economics, causality and explicit grid routing."""

import hashlib
import json
from dataclasses import FrozenInstanceError
from pathlib import Path
from typing import Optional, Union
from unittest.mock import Mock

import pandas as pd
import pytest

from backtester import Backtester
from base_strategy import TradingStrategy
from data_models import DataMetadata, OHLCVBar
from event_execution import EventEngine
from event_strategy import (
    AbsoluteStop,
    CancelStop,
    CashTarget,
    EntryRelativeStop,
    EventConfig,
    EventDrivenStrategy,
    ExecutionMode,
    ExposureTarget,
    RebalancePolicy,
    StopConflictPolicy,
    StrategyDecision,
    TradingState,
)
from performance import PerformanceAnalyzer
from strategies.ma_strategy import SimpleMAStrategy
from trading_ledger import ExecutionPhase, RecordKind


class ScriptedStrategy(EventDrivenStrategy):
    """Emit prescribed decisions and retain only delivered observations."""

    def __init__(
        self,
        config: Optional[EventConfig] = None,
        decisions: tuple = (),
    ) -> None:
        super().__init__(config)
        self.decisions = decisions
        self.observations = []

    def on_bar(
        self, bar: OHLCVBar, state: TradingState
    ) -> Optional[StrategyDecision]:
        index = len(self.observations)
        self.observations.append((bar, state))
        return self.decisions[index] if index < len(self.decisions) else None


def test_grid_executes_next_open_and_exposes_owned_results() -> None:
    """The first close cannot earn the gap before entry at the next open."""
    prices = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=200),
            "open": [100, 105] + [110] * 198,
            "close": [100] + [110] * 199,
        }
    )
    runner = Backtester(
        price_data=prices, initial_cash=1000, stake=0, commission=0
    )
    result = runner.run_backtest(
        ScriptedStrategy,
        [{"decisions": (StrategyDecision(ExposureTarget(0.5)),)}],
        execution_mode=ExecutionMode.ON_BAR,
    )
    assert result.attrs["succeeded"] == 1
    portfolio = runner.run_portfolios[0]
    assert portfolio.iloc[0]["portfolio_value"] == 1000
    assert portfolio.iloc[0]["strategy_returns"] == 0
    assert portfolio.iloc[0]["quantity"] == 0
    assert portfolio.iloc[1]["quantity"] == pytest.approx(100 / 21)
    assert portfolio.iloc[1]["cash"] == 500
    assert portfolio.iloc[1]["portfolio_value"] == pytest.approx(
        1023.809523809524
    )
    assert result.iloc[0]["total_return"] == pytest.approx(1 / 42)
    assert isinstance(runner.run_journals[0], tuple)
    portfolio.iloc[0, portfolio.columns.get_loc("cash")] = -999
    assert runner.run_portfolios[0].iloc[0]["cash"] == 1000


def run_script(
    opens: list,
    closes: list,
    decisions: tuple,
    **settings: object,
) -> tuple:
    """Use short normalized input without changing the public loader minimum."""
    config = EventConfig(
        initial_capital=1000, transaction_cost_bps=0, **settings
    )
    strategy = ScriptedStrategy(config, decisions)
    data = pd.DataFrame(
        {"open": opens, "close": closes},
        index=pd.date_range("2024-01-01", periods=len(opens), name="date"),
    )
    engine = EventEngine(config)
    return engine.run(strategy, data), engine, strategy


@pytest.mark.parametrize(
    "policy, quantities, cash",
    [
        (RebalancePolicy.EVERY_BAR, [0, 5, 2.5], [1000, 500, 1000]),
        (RebalancePolicy.ON_DECISION, [0, 5, 5], [1000, 500, 500]),
    ],
)
def test_persistent_cash_target_and_none(policy, quantities, cash) -> None:
    """None retains the target; only EVERY_BAR trades the price drift."""
    portfolio, engine, _ = run_script(
        [100, 100, 200],
        [100, 100, 200],
        (StrategyDecision(CashTarget(500)), None, None),
        rebalance_policy=policy,
    )
    assert portfolio["quantity"].tolist() == quantities
    assert portfolio["cash"].tolist() == cash
    assert portfolio["portfolio_value"].tolist() == [1000, 1000, 1500]
    assert len([r for r in engine.journal if r.kind is RecordKind.FILL]) == (
        2 if policy is RebalancePolicy.EVERY_BAR else 1
    )


def test_explicit_repeated_target_rebalances_on_decision() -> None:
    """An explicit same-valued target is not equivalent to no decision."""
    target = StrategyDecision(CashTarget(500))
    portfolio, engine, _ = run_script(
        [100, 100, 200],
        [100, 100, 200],
        (target, target, target),
        rebalance_policy=RebalancePolicy.ON_DECISION,
    )
    assert portfolio["quantity"].tolist() == [0, 5, 2.5]
    final = engine.journal[-1]
    assert final.kind is RecordKind.UNFILLED
    assert final.location.phase is ExecutionPhase.FINAL
    assert engine.journal[final.location.parent_id - 1].decision == target
    assert portfolio.iloc[-1]["portfolio_value"] == 1500
    assert portfolio.iloc[-1]["quantity"] == 2.5


@pytest.mark.parametrize("fraction", [-1, 1])
def test_full_fraction_accounts_for_entry_fee_once(fraction: int) -> None:
    """100% exposure consumes post-fee equity without borrowing the fee."""
    config = EventConfig(initial_capital=1000, transaction_cost_bps=10)
    strategy = ScriptedStrategy(
        config, (StrategyDecision(ExposureTarget(fraction)),)
    )
    engine = EventEngine(config)
    portfolio = engine.run(strategy, normalized([100, 100, 100]))
    assert portfolio["portfolio_value"].tolist() == pytest.approx(
        [1000, 999.000999000999, 999.000999000999]
    )
    assert portfolio.iloc[1]["quantity"] == pytest.approx(
        fraction * 9.99000999001
    )
    assert portfolio.iloc[1]["cash"] == pytest.approx(
        0 if fraction == 1 else 1998.001998001998, abs=1e-10
    )
    fills = [r.fill for r in engine.journal if r.fill]
    assert len(fills) == 1
    assert fills[0].fee == pytest.approx(0.999000999001)
    assert portfolio.attrs["execution_mode"] == "on_bar"
    assert "unit_strategy_returns" not in portfolio
    assert "unit_position" not in portfolio


def normalized(prices: list) -> pd.DataFrame:
    """Build simple indexed event data with no manufactured high or low."""
    return pd.DataFrame(
        {"open": prices, "close": prices},
        index=pd.date_range("2024-01-01", periods=len(prices), name="date"),
    )


@pytest.mark.parametrize("amount", [-1000, 1000])
def test_cash_target_rejects_unfunded_notional_without_fills(
    amount: int,
) -> None:
    """Cash targets keep exact notional and cannot borrow their fees."""
    config = EventConfig(initial_capital=1000, transaction_cost_bps=10)
    engine = EventEngine(config)
    strategy = ScriptedStrategy(config, (StrategyDecision(CashTarget(amount)),))
    with pytest.raises(ValueError, match="post-fee equity"):
        engine.run(strategy, normalized([100, 100]))
    assert not any(record.fill for record in engine.journal)
    assert engine.journal[-1].kind is RecordKind.REJECTION
    assert engine.journal[-1].after.cash == 1000


def test_cash_reduction_reversal_and_flat_charge_actual_turnover() -> None:
    """Fees debit once; reversals retain linked close/open portions."""
    config = EventConfig(initial_capital=1000, transaction_cost_bps=100)
    strategy = ScriptedStrategy(
        config,
        tuple(
            StrategyDecision(CashTarget(amount))
            for amount in (500, 250, -250, 0)
        ),
    )
    engine = EventEngine(config)
    portfolio = engine.run(strategy, normalized([100] * 5))
    assert portfolio["quantity"].tolist() == [0, 5, 2.5, -2.5, 0]
    assert portfolio["portfolio_value"].tolist() == [
        1000,
        995,
        992.5,
        987.5,
        985,
    ]
    assert portfolio["cash"].tolist() == [1000, 495, 742.5, 1237.5, 985]
    fills = [record for record in engine.journal if record.fill]
    assert [r.fill.fee for r in fills] == [5, 2.5, 2.5, 2.5, 2.5]
    assert fills[2].fill.fill_id == fills[3].fill.fill_id
    assert fills[2].after == fills[3].before


@pytest.mark.parametrize("amount", [-500, 500])
def test_cash_target_affordable_after_short_loss_roundoff(amount: int) -> None:
    """A 500 short loses 500 as price doubles, leaving 500 to allocate."""
    portfolio, engine, strategy = run_script(
        [7.77, 7.77, 15.54],
        [7.77, 7.77, 15.54],
        (
            StrategyDecision(CashTarget(-500)),
            StrategyDecision(CashTarget(amount)),
        ),
        rebalance_policy=RebalancePolicy.ON_DECISION,
    )
    state = strategy.observations[-1][1]
    assert portfolio["portfolio_value"].tolist() == pytest.approx(
        [1000, 1000, 500], rel=1e-14, abs=0
    )
    assert state.quantity == pytest.approx(amount / 15.54, rel=1e-14, abs=0)
    assert state.marked_value == pytest.approx(amount, rel=1e-14, abs=0)
    assert state.fees == 0
    assert state.context.active_target.target == CashTarget(amount)
    assert not any(r.kind is RecordKind.REJECTION for r in engine.journal)
    if amount > 0:
        fills = [r for r in engine.journal if r.fill]
        assert [r.fill.portion for r in fills] == ["open", "close", "open"]
        assert fills[1].fill.fill_id == fills[2].fill.fill_id
        assert state.gross_realized_pnl == pytest.approx(-500)


@pytest.mark.parametrize("amount", [-500.00000001, 500.00000001])
def test_cash_target_rejects_real_shortfall_after_short_loss(
    amount: float,
) -> None:
    """Roundoff allowance cannot fund a genuine 1e-8 notional shortfall."""
    config = EventConfig(initial_capital=1000, transaction_cost_bps=0)
    engine = EventEngine(config)
    strategy = ScriptedStrategy(
        config,
        (
            StrategyDecision(CashTarget(-500)),
            StrategyDecision(CashTarget(amount)),
        ),
    )
    with pytest.raises(ValueError, match="post-fee equity"):
        engine.run(strategy, normalized([7.77, 7.77, 15.54]))
    assert len([r for r in engine.journal if r.fill]) == 1
    assert engine.journal[-1].kind is RecordKind.REJECTION
    assert engine.journal[-1].after.quantity == -500 / 7.77


def test_cash_target_funding_has_no_absolute_tolerance_floor() -> None:
    """Tiny accounts cannot borrow an absolute currency rounding allowance."""
    config = EventConfig(initial_capital=1e-12, transaction_cost_bps=0)
    engine = EventEngine(config)
    strategy = ScriptedStrategy(config, (StrategyDecision(CashTarget(2e-12)),))
    with pytest.raises(ValueError, match="post-fee equity"):
        engine.run(strategy, normalized([1, 1]))
    assert not any(r.fill for r in engine.journal)


@pytest.mark.parametrize("target", [CashTarget(0), ExposureTarget(0)])
@pytest.mark.parametrize("scale", [1, 1e-12])
def test_fully_funded_zero_equity_exit(
    target: Union[CashTarget, ExposureTarget], scale: float
) -> None:
    """515 capital minus 5 entry fee, 500 loss and 10 exit fee leaves zero."""
    config = EventConfig(
        initial_capital=515 * scale,
        transaction_cost_bps=100,
        rebalance_policy=RebalancePolicy.ON_DECISION,
    )
    strategy = ScriptedStrategy(
        config,
        (StrategyDecision(CashTarget(-500 * scale)), StrategyDecision(target)),
    )
    engine = EventEngine(config)
    portfolio = engine.run(strategy, normalized([7.77, 7.77, 15.54, 15.54]))
    assert portfolio["portfolio_value"].tolist() == pytest.approx(
        [515 * scale, 510 * scale, 0, 0], rel=1e-14, abs=0
    )
    returns = portfolio["strategy_returns"].tolist()
    # The ratio-minus-one return loses precision near one; allow two binary64
    # epsilons here, independently of the exact flat/zero-equity assertions.
    assert returns[1] == pytest.approx(-1 / 103, rel=0, abs=4.44e-16)
    assert [returns[0], *returns[2:]] == [0, -1, 0]
    state = strategy.observations[-1][1]
    assert state.cash == state.equity == state.quantity == 0
    assert state.marked_value == state.actual_exposure == 0
    assert state.average_entry is None
    assert state.gross_realized_pnl == pytest.approx(
        -500 * scale, rel=1e-14, abs=0
    )
    assert state.fees == pytest.approx(15 * scale, rel=1e-14, abs=0)
    fills = [r for r in engine.journal if r.fill]
    assert len(fills) == 2
    assert fills[1].fill.quantity == -fills[0].fill.quantity
    assert fills[0].fill.quantity * 7.77 == pytest.approx(
        -500 * scale, rel=1e-14, abs=0
    )
    assert [r.fill.fee for r in fills] == pytest.approx(
        [5 * scale, 10 * scale], rel=1e-14, abs=0
    )
    assert fills[-1].after.cash == fills[-1].after.quantity == 0
    assert not any(r.kind is RecordKind.REJECTION for r in engine.journal)


@pytest.mark.parametrize("target", [CashTarget(0), ExposureTarget(0)])
@pytest.mark.parametrize("scale", [1, 1e-12])
def test_zero_equity_exit_rejects_genuine_deficit(
    target: Union[CashTarget, ExposureTarget], scale: float
) -> None:
    """A real deficit larger than cancellation error cannot fund closing fees."""
    config = EventConfig(
        initial_capital=(515 - 1e-10) * scale,
        transaction_cost_bps=100,
        rebalance_policy=RebalancePolicy.ON_DECISION,
    )
    engine = EventEngine(config)
    strategy = ScriptedStrategy(
        config,
        (StrategyDecision(CashTarget(-500 * scale)), StrategyDecision(target)),
    )
    with pytest.raises(ValueError, match="post-fee equity"):
        engine.run(strategy, normalized([7.77, 7.77, 15.54]))
    fills = [r for r in engine.journal if r.fill]
    assert len(fills) == 1
    assert engine.journal[-1].kind is RecordKind.REJECTION
    assert engine.journal[-1].after == fills[0].after


def test_gap_belongs_to_old_holdings_and_new_side_earns_intrabar() -> None:
    """Entry misses the initial gap; reversal owns only its later price move."""
    portfolio, _, strategy = run_script(
        [100, 105, 120],
        [100, 110, 90],
        (StrategyDecision(CashTarget(525)), StrategyDecision(CashTarget(-600))),
        rebalance_policy=RebalancePolicy.ON_DECISION,
    )
    assert portfolio["quantity"].tolist() == [0, 5, -5]
    assert portfolio["portfolio_value"].tolist() == [1000, 1025, 1225]
    state = strategy.observations[-1][1]
    assert state.gross_realized_pnl == 75
    assert state.unrealized_pnl == 150
    assert state.average_entry == 120


def test_future_perturbation_and_frozen_past_observations() -> None:
    """Only delivered immutable bars/state affect a callback's earlier path."""
    first = run_script(
        [100, 100, 120, 130],
        [100, 110, 125, 130],
        (StrategyDecision(ExposureTarget(0.5)),),
    )
    second = run_script(
        [100, 100, 120, 900],
        [100, 110, 125, 800],
        (StrategyDecision(ExposureTarget(0.5)),),
    )
    assert first[2].observations[:3] == second[2].observations[:3]
    cutoff = pd.Timestamp("2024-01-04")
    assert tuple(
        r for r in first[1].journal if r.location.timestamp < cutoff
    ) == tuple(r for r in second[1].journal if r.location.timestamp < cutoff)
    bar, state = first[2].observations[0]
    assert state.cash == 1000 and state.quantity == 0
    assert not hasattr(state, "history") and not hasattr(state, "journal")
    with pytest.raises(FrozenInstanceError):
        state.cash = 0
    with pytest.raises(TypeError):
        bar.extras["future"] = 1
    with pytest.raises(FrozenInstanceError):
        first[1].journal[0].after.cash = 0
    identical = run_script(
        [100, 100, 120, 130],
        [100, 110, 125, 130],
        (StrategyDecision(ExposureTarget(0.5)),),
    )
    assert first[1].journal == identical[1].journal


@pytest.mark.parametrize(
    "bad", [None, float("nan"), float("inf"), 0, -1, True, "100"]
)
def test_invalid_event_open_is_rejected(bad: object) -> None:
    """Open validation belongs only to the event route and never fills OHL."""
    data = normalized([100, 100])
    data["open"] = [bad, bad]
    with pytest.raises(ValueError, match="open"):
        EventEngine(EventConfig()).run(ScriptedStrategy(), data)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), 0, -1])
def test_invalid_event_close_is_rejected(bad: float) -> None:
    """Unresolved missing or invalid closes cannot become a marked account."""
    data = normalized([100, 100])
    data["close"] = [bad, bad]
    with pytest.raises(ValueError, match="close"):
        EventEngine(EventConfig()).run(ScriptedStrategy(), data)


@pytest.mark.parametrize(
    "labels",
    [
        [pd.Timestamp("2024-01-01")] * 2,
        [pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-01")],
        [pd.Timestamp("2024-01-01"), pd.NaT],
        [0, 1],
    ],
)
def test_event_timestamps_must_be_strictly_increasing(labels: list) -> None:
    """Event execution never sorts or fabricates observation labels."""
    data = normalized([100, 100])
    data.index = pd.Index(labels)
    with pytest.raises(ValueError, match="timestamps"):
        EventEngine(EventConfig()).run(ScriptedStrategy(), data)


def test_zero_equity_flat_and_nonflat_boundaries() -> None:
    """A spent flat account stays finite; new exposure fails explicitly."""
    # 100% commission: buy 5@100 costs 500; sell 5@100 costs the other 500.
    config = EventConfig(initial_capital=1000, transaction_cost_bps=10000)
    decisions = tuple(StrategyDecision(CashTarget(v)) for v in (500, 0, 0))
    engine = EventEngine(config)
    portfolio = engine.run(
        ScriptedStrategy(config, decisions), normalized([100] * 4)
    )
    assert portfolio["portfolio_value"].tolist() == [1000, 500, 0, 0]
    assert portfolio["strategy_returns"].tolist() == [0, -0.5, -1, 0]
    assert portfolio["position"].tolist() == [0, 1, 0, 0]
    for target in (CashTarget(1), ExposureTarget(0.5), CashTarget(-1)):
        engine = EventEngine(config)
        with pytest.raises(ValueError, match="zero equity"):
            engine.run(
                ScriptedStrategy(
                    config, decisions[:2] + (StrategyDecision(target),)
                ),
                normalized([100] * 4),
            )
    with pytest.raises(ValueError, match="positive equity"):
        run_script(
            [100, 100, 200],
            [100, 100, 200],
            (StrategyDecision(ExposureTarget(-1)),),
        )
    with pytest.raises(ValueError, match="nonnegative"):
        run_script(
            [100, 100, 201],
            [100, 100, 201],
            (StrategyDecision(ExposureTarget(-1)),),
        )


class IsolatedStrategy(ScriptedStrategy):
    """Exercise failures and mutations without shared callback state."""

    def __init__(self, config: EventConfig, case: str = "hold") -> None:
        target = -500 if case == "short" else 500
        super().__init__(config, (StrategyDecision(CashTarget(target)),))
        self.case = case

    def on_bar(
        self, bar: OHLCVBar, state: TradingState
    ) -> Optional[StrategyDecision]:
        assert not self.observations or self.observations[0][1].cash == 1000
        if self.case == "fail" and len(self.observations) == 1:
            raise RuntimeError("intentional callback failure")
        if self.case == "invalid":
            return 1
        if self.case == "mutate":
            with pytest.raises(FrozenInstanceError):
                state.context.active_target = None
            with pytest.raises(FrozenInstanceError):
                bar.close = 1
            # Replacing the strategy's config cannot mutate the engine config.
            self.config = EventConfig(initial_capital=7, transaction_cost_bps=0)
        return super().on_bar(bar, state)


def test_mixed_grid_isolation_failures_frequency_and_snapshot(
    tmp_path, monkeypatch
) -> None:
    """Acquire once, retain failed audits, and map ranked rows to attempts."""
    prices = normalized([100, 100, 110] + [110] * 197).reset_index()
    runner = Backtester(
        price_data=prices,
        initial_cash=1000,
        stake=0,
        commission=0,
        metadata=DataMetadata(interval="hourly"),
        periods_per_year=1000,
    )
    calls = []
    original = TradingStrategy.load_data

    def track_load(self, **kwargs):
        calls.append(1)
        return original(self, **kwargs)

    monkeypatch.setattr(TradingStrategy, "load_data", track_load)
    cases = ["fail", "hold", "invalid", "mutate", "short"]
    result = runner.run_backtest(
        IsolatedStrategy,
        [{"case": case} for case in cases],
        execution_mode=ExecutionMode.ON_BAR,
        rebalance_policy=RebalancePolicy.ON_DECISION,
    )
    assert result.attrs["attempted"] == 5
    assert result.attrs["succeeded"] == 3
    assert result.attrs["failed"] == 2
    assert [f["params"]["case"] for f in result.attrs["failures"]] == [
        "fail",
        "invalid",
    ]
    assert result["case"].tolist()[:2] == ["hold", "mutate"]
    assert result.attrs["run_indices"] == [1, 3, 4]
    assert result["total_return"].tolist() == pytest.approx([0.05, 0.05, -0.05])
    assert result["annual_return"].tolist() == pytest.approx(
        [0.25, 0.25, -0.25]
    )
    portfolios = runner.run_portfolios
    journals = runner.run_journals
    assert portfolios[0] is portfolios[2] is None
    assert journals[0][-1].kind is RecordKind.REJECTION
    assert journals[2][-1].kind is RecordKind.REJECTION
    pd.testing.assert_frame_equal(portfolios[1], portfolios[3])
    assert journals[1] == journals[3]
    assert portfolios[1].attrs["analysis_settings"] == {
        "periods_per_year": 1000.0,
        "interval": "hourly",
        "annualization_legacy_default": False,
    }
    exported = runner.save_data_snapshot(str(tmp_path))
    saved = Path(exported["data_path"]).read_bytes()
    assert hashlib.sha256(saved).hexdigest() == result.attrs["data_sha256"]
    expected = prices.to_csv(
        index=False, lineterminator="\n", float_format="%.17g"
    ).encode()
    assert saved == expected
    metadata = json.loads(
        Path(exported["metadata_path"]).read_text(encoding="utf-8")
    )
    settings = metadata["runs"][0]["execution_settings"]
    assert settings["rebalance_policy"] == "on_decision"
    assert settings["stop_conflict_policy"] == "stop_first"
    assert "stake" not in settings and "exposure_mode" not in settings
    legacy = runner.run_backtest(SimpleMAStrategy, [{}])
    assert legacy.attrs["succeeded"] == 1
    assert legacy.attrs["data_sha256"] == result.attrs["data_sha256"]
    assert (
        len(calls) == 2
    )  # acquisition plus the legacy strategy's snapshot load
    assert runner.run_journals == ((),)
    assert portfolios[1].iloc[-1]["portfolio_value"] == 1050
    assert journals[0][-1].location.reason == "intentional callback failure"
    portfolios[1].attrs["analysis_settings"]["periods_per_year"] = 1
    assert (
        runner.run_portfolios[0].attrs["analysis_settings"]["periods_per_year"]
        == 1000
    )


def test_event_metrics_reject_legacy_reconstruction_and_trade_average() -> None:
    """Equity metrics work; legacy return reconstruction is invalid."""
    portfolio, _, _ = run_script(
        [100, 100, 110],
        [100, 100, 110],
        (StrategyDecision(CashTarget(500)),),
    )
    analyzer = PerformanceAnalyzer(
        1000,
        0,
        0.001,
        optional_metrics=["win_ratio", "sortino_ratio", "calmar_ratio"],
    )
    metrics = analyzer.analyze(portfolio)
    assert metrics["total_return"] == pytest.approx(0.05)
    assert metrics["win_ratio"] == 1 / 3
    assert metrics["annual_return"] == pytest.approx(4.2)
    with pytest.raises(ValueError, match="strategy reruns"):
        analyzer.compare_stakes(portfolio, [0, 500])
    analyzer.optional_metrics = ["avg_trade_return"]
    with pytest.raises(ValueError, match="avg_trade_return"):
        analyzer.analyze(portfolio)


@pytest.mark.parametrize(
    "policy_name", ["rebalance_policy", "stop_conflict_policy"]
)
def test_grid_requires_enum_policies_on_empty_grid(policy_name: str) -> None:
    """Policy strings never silently default, even when no run is requested."""
    runner = Backtester(price_data=normalized([100] * 200).reset_index())
    with pytest.raises(TypeError, match=policy_name):
        runner.run_backtest(
            ScriptedStrategy,
            [],
            execution_mode=ExecutionMode.ON_BAR,
            **{policy_name: "default"},
        )


def test_event_loader_minimum_and_duplicate_rejection_preserve_legacy() -> None:
    """The event route adds timestamp/open checks without changing loading."""
    short = Backtester(price_data=normalized([100] * 199).reset_index())
    result = short.run_backtest(
        ScriptedStrategy, [{}], execution_mode=ExecutionMode.ON_BAR
    )
    assert result.attrs["failed"] == 1
    assert "minimum 200" in result.attrs["failures"][0]["error"]
    data = normalized([100] * 200).reset_index()
    data.loc[1, "date"] = data.loc[0, "date"]
    runner = Backtester(price_data=data)
    result = runner.run_backtest(
        ScriptedStrategy, [{}], execution_mode=ExecutionMode.ON_BAR
    )
    assert result.attrs["failed"] == 1
    assert "unique" in result.attrs["failures"][0]["error"]
    assert runner.run_backtest(SimpleMAStrategy, [{}]).attrs["succeeded"] == 1
    close_only = Backtester(price_data=data.drop(columns="open"))
    result = close_only.run_backtest(
        ScriptedStrategy, [{}], execution_mode=ExecutionMode.ON_BAR
    )
    assert result.attrs["failed"] == 1
    assert (
        close_only.run_backtest(SimpleMAStrategy, [{}]).attrs["succeeded"] == 1
    )


def test_tiny_explicit_change_is_not_rounded_to_noop() -> None:
    """Remembered no-ops must not mask even small genuinely changed targets."""
    portfolio, engine, _ = run_script(
        [100, 100, 100],
        [100, 100, 100],
        (
            StrategyDecision(CashTarget(500)),
            StrategyDecision(CashTarget(500.00000001)),
        ),
    )
    fills = [r.fill for r in engine.journal if r.fill]
    assert len(fills) == 2
    assert fills[-1].quantity > 0
    assert portfolio.iloc[-1]["quantity"] > 5


def test_percentage_drift_sizes_against_post_fee_equity() -> None:
    """A drift reduction solves fees on the actual sale, not on target value."""
    config = EventConfig(initial_capital=1000, transaction_cost_bps=100)
    strategy = ScriptedStrategy(
        config, (StrategyDecision(ExposureTarget(0.5)),)
    )
    engine = EventEngine(config)
    portfolio = engine.run(strategy, normalized([100, 100, 200]))
    # First notional 1000/2.01, then sell 250.006250156254 notional at 200.
    assert portfolio.iloc[1]["quantity"] == pytest.approx(4.975124378109453)
    assert portfolio.iloc[2]["quantity"] == pytest.approx(3.725093127328184)
    assert portfolio.iloc[2]["portfolio_value"] == pytest.approx(
        1490.037250931273
    )
    assert portfolio.iloc[2]["position"] == pytest.approx(0.5)
    assert portfolio.iloc[2]["fees"] == pytest.approx(7.475186879672)


@pytest.mark.parametrize("price", [105.1, 7.77, 100.13, 3.14])
def test_zero_fraction_closes_exact_quantity(price: float) -> None:
    """Explicit flat leaves no dust position after fractional-share holdings."""
    portfolio, engine, _ = run_script(
        [price] * 3,
        [price] * 3,
        (
            StrategyDecision(CashTarget(333)),
            StrategyDecision(ExposureTarget(0)),
        ),
    )
    assert portfolio.iloc[-1]["quantity"] == 0
    fills = [record.fill for record in engine.journal if record.fill]
    assert fills[1].quantity == -fills[0].quantity


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("fee_bps", [0, 10])
@pytest.mark.parametrize("policy", list(StopConflictPolicy))
def test_zero_fraction_at_changed_price_invalidates_old_protection(
    sign: int, fee_bps: int, policy: StopConflictPolicy
) -> None:
    """Exact flat clears basis/protection so a fresh entry survives next open."""
    config = EventConfig(
        initial_capital=1000,
        transaction_cost_bps=fee_bps,
        stop_conflict_policy=policy,
    )
    strategy = ScriptedStrategy(
        config,
        (
            StrategyDecision(CashTarget(sign * 333)),
            StrategyDecision(ExposureTarget(0)),
            StrategyDecision(CashTarget(sign * 100)),
        ),
    )
    engine = EventEngine(config)
    fake = Mock()
    fake.at_open.side_effect = lambda state, price: (
        state.timestamp.day == 4 and not fake.invalidate.called
    )
    fake.within_bar.return_value = None
    engine._protection = fake
    portfolio = engine.run(strategy, normalized([100, 100.01, 101.23, 101.23]))
    flat = strategy.observations[2][1]
    assert portfolio.iloc[2]["quantity"] == flat.quantity == 0
    assert flat.average_entry is None
    assert flat.marked_value == flat.unrealized_pnl == 0
    fills = [r for r in engine.journal if r.fill]
    assert [r.fill.portion for r in fills] == ["open", "close", "open"]
    assert fills[1].fill.quantity == -fills[0].fill.quantity
    assert fills[1].fill.fee == pytest.approx(
        (333 / 100.01) * 101.23 * fee_bps / 10000
    )
    fake.invalidate.assert_called_once_with()
    assert any(
        "invalidate old-side" in r.location.reason
        and r.location.timestamp == pd.Timestamp("2024-01-03")
        for r in engine.journal
    )
    assert not any(
        r.location.reason == "protection exit" for r in engine.journal
    )
    assert portfolio.iloc[3]["quantity"] == pytest.approx(sign * 100 / 101.23)
    assert strategy.observations[3][
        1
    ].context.active_target.target == CashTarget(sign * 100)


@pytest.mark.parametrize("target", [CashTarget(0), ExposureTarget(0)])
def test_flat_target_still_rejects_unfunded_exit_fees(target: object) -> None:
    """Flattening cannot bypass funding: 750 equity cannot pay a 1000 fee."""
    config = EventConfig(initial_capital=1000, transaction_cost_bps=20000)
    engine = EventEngine(config)
    strategy = ScriptedStrategy(
        config, (StrategyDecision(CashTarget(250)), StrategyDecision(target))
    )
    with pytest.raises(ValueError, match="post-fee equity"):
        engine.run(strategy, normalized([100, 100, 200]))
    fills = [r for r in engine.journal if r.fill]
    assert len(fills) == 1
    assert fills[0].fill.fee == 500
    assert engine.journal[-1].kind is RecordKind.REJECTION
    assert engine.journal[-1].after.quantity == 2.5


def test_later_invalid_bar_retains_explicit_rejection_and_pending_target() -> (
    None
):
    """Validation failure after a decision must remain visible in the audit."""
    engine = EventEngine(EventConfig())
    strategy = ScriptedStrategy(decisions=(StrategyDecision(CashTarget(100)),))
    data = normalized([100, float("inf")])
    with pytest.raises(ValueError, match="close"):
        engine.run(strategy, data)
    assert engine.journal[-1].kind is RecordKind.REJECTION
    assert engine.journal[-1].location.timestamp == data.index[1]
    assert engine.journal[-1].location.parent_id is not None
    assert engine.journal[-1].context_after.pending_target.target == CashTarget(
        100
    )


@pytest.mark.parametrize("command", ["absolute", "relative", "cancel"])
@pytest.mark.parametrize("combined", [False, True])
def test_native_commands_execute_with_linked_audit(
    command: str, combined: bool
) -> None:
    """Task5B replaces the temporary rejection with audited native actions."""
    stop = {
        "absolute": AbsoluteStop(95),
        "relative": EntryRelativeStop(0.05),
        "cancel": CancelStop(),
    }[command]
    decision = StrategyDecision(CashTarget(500) if combined else None, stop)
    config = EventConfig(transaction_cost_bps=0)
    engine = EventEngine(config)
    strategy = ScriptedStrategy(
        config, (StrategyDecision(CashTarget(500)), decision)
    )
    data = normalized([100] * 3).assign(high=100, low=100)
    portfolio = engine.run(strategy, data)
    assert portfolio["quantity"].tolist() == [0, 5, 5]
    assert [r.fill.quantity for r in engine.journal if r.fill] == [5]
    created = [r for r in engine.journal if r.location.reason == "stop created"]
    assert len(created) == 1
    assert created[0].location.phase is ExecutionPhase.CLOSE
    origin = engine.journal[created[0].location.parent_id - 1]
    assert origin.kind is RecordKind.DECISION
    assert origin.decision == decision
    context = engine.journal[-1].context_after
    assert context.pending_target is None
    assert context.pending_stop is None
    assert (
        context.active_stop is None
        if command == "cancel"
        else context.active_stop.price == 95
    )
    assert not any(r.kind is RecordKind.REJECTION for r in engine.journal)


def test_native_rejection_isolated_from_target_only_grid_attempts() -> None:
    """Missing protected OHLC fails without leaking into target-only attempts."""
    prices = normalized([100] * 200).reset_index()
    runner = Backtester(
        price_data=prices, initial_cash=1000, stake=0, commission=0
    )
    result = runner.run_backtest(
        ScriptedStrategy,
        [
            {
                "decisions": (
                    StrategyDecision(CashTarget(500), AbsoluteStop(95)),
                )
            },
            {"decisions": (StrategyDecision(CashTarget(500)),)},
        ],
        execution_mode=ExecutionMode.ON_BAR,
    )
    assert result.attrs["failed"] == result.attrs["succeeded"] == 1
    assert result.attrs["failures"][0]["error_type"] == "ValueError"
    assert "OHLC" in result.attrs["failures"][0]["error"]
    assert runner.run_portfolios[0] is None
    assert runner.run_portfolios[1]["quantity"].tolist() == [0] + [5] * 199
    assert runner.run_journals[0][-1].kind is RecordKind.REJECTION
    assert not any(record.fill for record in runner.run_journals[0])
    assert all(
        record.context_after.pending_stop is None
        for record in runner.run_journals[1]
    )
