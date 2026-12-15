"""Offline worked mean-reversion strategy with native protection."""

import pandas as pd

from backtester import Backtester
from data_models import DataMetadata
from event_strategy import ExecutionMode, ExposureTarget
from strategies.mean_reversion_strategy import MeanReversionWithStopLoss


def synthetic_prices() -> pd.DataFrame:
    """Return deterministic daily OHLC containing recovery and stop scenarios."""
    rows = [(100.0, 100.0, 100.0, 100.0)] * 240
    # Three isolated discounts after flat history: recovery, intrabar stop,
    # then an opening gap. Tuples are (open, high, low, close).
    rows[19:22] = [(97, 97, 97, 97), (98, 100, 97, 100), (101,) * 4]
    rows[79:81] = [(97,) * 4, (98, 100, 92, 100)]
    rows[139:142] = [
        (97,) * 4,
        (98, 98, 96, 97),
        (90, 100, 89, 100),
    ]
    return pd.DataFrame(
        rows,
        columns=["open", "high", "low", "close"],
        index=pd.date_range("2024-01-01", periods=len(rows), name="date"),
        dtype=float,
    ).reset_index()


def main() -> None:
    """Run the offline demonstration and print its configuration and audit."""
    parameters = {
        "lookback": 20,
        "entry_threshold": 0.02,
        "stop_distance": 0.05,
        "entry_target": ExposureTarget(0.5),
    }
    prices = synthetic_prices()
    runner = Backtester(
        price_data=prices,
        initial_cash=1000,
        stake=0,  # Legacy setting; event sizing comes only from entry_target.
        commission=0.001,  # 10 bps per fill, including protective exits.
        periods_per_year=252,
        metadata=DataMetadata(source="synthetic", interval="1d"),
    )
    result = runner.run_backtest(
        MeanReversionWithStopLoss,
        [parameters],
        execution_mode=ExecutionMode.ON_BAR,
    )
    if result.attrs["failed"]:
        raise RuntimeError(f"Example failed: {runner.last_failures}")
    portfolio = runner.run_portfolios[0]
    journal = runner.run_journals[0]
    print("Mean reversion with native stops (synthetic OHLC)")
    print(f"Execution mode: {portfolio.attrs['execution_mode']}")
    print(f"Rows: {len(prices)}; parameters: {parameters}")
    print(f"Engine configuration: {journal[0].config}")
    print("Scenarios: mean exit, intrabar stop, opening gap stop")
    print(result.to_string(index=False))
    final = portfolio.iloc[-1]
    print(
        f"Final equity: {final.portfolio_value:.6f}; "
        f"cash: {final.cash:.6f}; quantity: {final.quantity:.6f}; "
        f"fees: {final.fees:.6f}"
    )
    print("Decision, stop and fill audit (IDs link to the full run journal):")
    for record in journal:
        if not (
            record.decision or record.fill or "stop" in record.location.reason
        ) or record.location.reason.startswith("opening policy:"):
            continue
        print(
            f"id={record.record_id} parent={record.location.parent_id} "
            f"{record.location.timestamp.date()} "
            f"{record.location.phase.value}: {record.location.reason}"
        )
        if record.decision:
            print(f"  {record.decision}")
        if record.fill:
            print(f"  {record.fill}")
        stop = (
            record.context_after.active_stop
            or record.context_after.scheduled_stop
            or record.context_after.pending_stop
        )
        if stop:
            print(
                f"  stop_id={stop.stop_id} status={stop.status.value} "
                f"price={stop.price}"
            )


if __name__ == "__main__":
    main()
