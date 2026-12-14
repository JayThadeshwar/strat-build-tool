"""Run and report the example SMA and EMA parameter grids."""

import argparse
import itertools
from typing import Optional, Sequence

import pandas as pd

from backtester import Backtester
from strategies.ema_strategy import EMAStrategy
from strategies.ma_strategy import SimpleMAStrategy


def run_strategy_backtest(
    backtester, strategy_class, strategy_name, param_grid
):
    """Export successful rows and report complete or partial grid failure."""
    print(f"\n=== Backtesting {strategy_name} ===")
    try:
        results = backtester.run_backtest(strategy_class, param_grid)
        attempted = results.attrs.get("attempted", len(param_grid))
        succeeded = len(results)
        failed = results.attrs.get("failed", attempted - succeeded)
        partial = " (partial results)" if succeeded and failed else ""
        print(
            f"{strategy_name}: {succeeded}/{attempted} configurations "
            f"succeeded; {failed} failed{partial}."
        )
        for failure in results.attrs.get("failures", []):
            print(
                f"  Failed {failure['params']}: "
                f"{failure['error_type']}: {failure['error']}"
            )
        if results.empty:
            print(f"No valid results generated for {strategy_name}.")
            return None

        print(f"\nResults for {backtester.ticker} ({strategy_name})")
        print(results.round(4).to_string(index=False))
        backtester.save_backtest_results(results, strategy_name)
        print(
            f"\nResults saved to 'backtest_results/"
            f"{backtester.ticker}_{strategy_name}_backtest.csv'"
        )

        best = results.iloc[0]
        print(f"\nBest {strategy_name} Configuration")
        parameter_names = dict.fromkeys(
            name for params in param_grid for name in params
        )
        for param in parameter_names:
            if param in best:
                print(f"{param.replace('_', ' ').title()}: {best[param]}")
        print(f"Total Return:   {best['total_return']:.2%}")
        print(f"Annual Return:  {best['annual_return']:.2%}")
        print(f"Sharpe Ratio:   {best['sharpe_ratio']:.2f}")
        print(f"Max Drawdown:   {best['max_drawdown']:.2%}")
        for metric in backtester.analyzer.optional_metrics:
            print(f"{metric.replace('_', ' ').title()}: {best[metric]:.4f}")
        return results
    except Exception as error:
        print(
            "Backtest, export, or reporting failed for "
            f"{strategy_name}: {error}"
        )
        return None


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse exposure settings for the example backtests."""
    parser = argparse.ArgumentParser(
        description="Compare SMA and EMA backtests using Yahoo Finance prices."
    )
    parser.add_argument(
        "--exposure-mode",
        choices=("proportional", "fixed_cash"),
        default="proportional",
        help=(
            "proportional compounds a fixed fraction of equity (default); "
            "fixed_cash keeps the cash exposure equal to the configured stake"
        ),
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Return zero only when both grids fully succeed, including exports."""
    args = parse_args(argv)
    exposure_labels = {
        "proportional": "Proportional / Compounding Exposure",
        "fixed_cash": "Fixed Cash Exposure",
    }
    print(f"Exposure mode: {exposure_labels[args.exposure_mode]}")

    # Set up backtester with optional metrics
    backtester = Backtester(
        ticker="AAPL",
        start="2020-01-01",
        end="2023-12-31",
        initial_cash=100000.0,
        stake=50000.0,
        commission=0.001,
        exposure_mode=args.exposure_mode,
        optional_metrics=["sortino_ratio", "win_ratio", "calmar_ratio"],
    )

    # Define parameter grid for strategies
    short_windows = [20, 50, 100]
    long_windows = [100, 200, 300]
    param_grid = [
        {"short_window": short, "long_window": long}
        for short, long in itertools.product(short_windows, long_windows)
        if short < long
    ]
    ema_param_grid = [
        {"short_span": short, "long_span": long}
        for short, long in itertools.product(short_windows, long_windows)
        if short < long
    ]

    # Run backtests for both strategies
    sma_results = run_strategy_backtest(
        backtester, SimpleMAStrategy, "SimpleMAStrategy", param_grid
    )
    ema_results = run_strategy_backtest(
        backtester, EMAStrategy, "EMAStrategy", ema_param_grid
    )

    snapshot_saved = True
    try:
        snapshot = backtester.save_data_snapshot()
        if snapshot is not None:
            print(f"\nPrice snapshot saved to '{snapshot['data_path']}'")
            print(f"Snapshot metadata saved to '{snapshot['metadata_path']}'")
            print(f"Snapshot SHA-256: {snapshot['sha256']}")
    except Exception as error:
        print(f"Price snapshot export failed: {error}")
        snapshot_saved = False

    try:
        # Compare best results
        if sma_results is not None and ema_results is not None:
            print("\n=== Strategy Comparison ===")
            best_sma = sma_results.iloc[0]
            best_ema = ema_results.iloc[0]
            comparison = pd.DataFrame(
                {
                    "Strategy": ["SMA", "EMA"],
                    "Sharpe Ratio": [
                        best_sma["sharpe_ratio"],
                        best_ema["sharpe_ratio"],
                    ],
                    "Total Return": [
                        best_sma["total_return"],
                        best_ema["total_return"],
                    ],
                    "Max Drawdown": [
                        best_sma["max_drawdown"],
                        best_ema["max_drawdown"],
                    ],
                    "Sortino Ratio": [
                        best_sma.get("sortino_ratio", 0),
                        best_ema.get("sortino_ratio", 0),
                    ],
                    "Calmar Ratio": [
                        best_sma.get("calmar_ratio", 0),
                        best_ema.get("calmar_ratio", 0),
                    ],
                }
            )
            print(comparison.round(4).to_string(index=False))
    except Exception as error:
        print(f"Strategy comparison failed: {error}")
        return 1

    complete = snapshot_saved and all(
        results is not None
        and not results.empty
        and len(results) == len(grid)
        and results.attrs.get("failed", 0) == 0
        and not results.attrs.get("failures", [])
        for results, grid in (
            (sma_results, param_grid),
            (ema_results, ema_param_grid),
        )
    )
    if not complete:
        print("Backtesting incomplete: one or more runs or exports failed.")
    return 0 if complete else 1


if __name__ == "__main__":
    raise SystemExit(main())
