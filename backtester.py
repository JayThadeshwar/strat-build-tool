"""Run parameter grids with shared price snapshots and explicit run outcomes."""

import hashlib
import json
import os
import re
from copy import deepcopy
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Type

import pandas as pd
import yfinance as yf

from base_strategy import TradingConfig, TradingStrategy
from performance import PerformanceAnalyzer


class Backtester:
    """Generic tool to backtest trading strategies with different parameters."""

    def __init__(
        self,
        ticker: str,
        start: str,
        end: str,
        initial_cash: float = 100000.0,
        stake: float = 50000.0,
        commission: float = 0.001,
        optional_metrics: List[str] = None,
        *,
        exposure_mode: str = "proportional",
    ):
        self.ticker = ticker
        self.start = start
        self.end = end
        self.config = TradingConfig(
            initial_capital=initial_cash,
            transaction_cost_bps=commission * 10000,
            stake=stake,
            exposure_mode=exposure_mode,
        )
        self.last_failures: List[Dict[str, Any]] = []
        self.refresh_data()
        self.stake = stake
        self.analyzer = PerformanceAnalyzer(
            initial_cash,
            stake,
            commission,
            optional_metrics=optional_metrics,
            exposure_mode=exposure_mode,
        )

    def refresh_data(self) -> None:
        """Discard cached prices and errors; the next nonempty grid reloads."""
        self._data_key: Optional[Tuple[str, str, str]] = None
        self._price_snapshot: Optional[pd.DataFrame] = None
        self._snapshot_bytes: Optional[bytes] = None
        self._data_error: Optional[str] = None
        self._snapshot_metadata: Dict[str, Any] = {}
        self._run_history: List[Dict[str, Any]] = []

    def _select_data_key(self) -> Tuple[str, str, str]:
        """Select the current normalized request without downloading data."""
        if not isinstance(self.ticker, str) or not self.ticker.strip():
            self.refresh_data()
            raise ValueError("Ticker must be a non-empty string")
        key = (self.ticker.strip().upper(), str(self.start), str(self.end))
        if self._data_key != key:
            self.refresh_data()
            self._data_key = key
        return key

    def _get_price_snapshot(self) -> pd.DataFrame:
        """Acquire prices once and retain acquisition failures until refresh."""
        ticker, start, end = self._select_data_key()
        if self._data_error is not None:
            raise ValueError(self._data_error)
        if self._price_snapshot is None:
            try:
                loader = TradingStrategy()
                loader.load_data(ticker=ticker, start=start, end=end)
                snapshot = loader.price_data.reset_index()[["date", "close"]]
                snapshot = snapshot.copy(deep=True)
                csv_bytes = snapshot.to_csv(
                    index=False, lineterminator="\n", float_format="%.17g"
                ).encode("utf-8")
                self._snapshot_metadata = {
                    "ticker": ticker,
                    "requested_start": start,
                    "requested_end": end,
                    "actual_start": snapshot["date"].iloc[0].isoformat(),
                    "actual_end": snapshot["date"].iloc[-1].isoformat(),
                    "row_count": len(snapshot),
                    "retrieved_at": datetime.now(timezone.utc).isoformat(),
                    "provider": "yfinance",
                    "provider_version": yf.__version__,
                    "provider_options": {"auto_adjust": True},
                    "sha256": hashlib.sha256(csv_bytes).hexdigest(),
                }
                self._snapshot_bytes = csv_bytes
                self._price_snapshot = snapshot
            except Exception as error:
                self._data_error = (
                    f"Price snapshot acquisition failed: {error}. "
                    "Call refresh_data() to retry."
                )
                raise ValueError(self._data_error) from error
        return self._price_snapshot

    def save_data_snapshot(
        self, output_dir: str = "backtest_results"
    ) -> Optional[Dict[str, str]]:
        """Export cached price bytes and run metadata without downloading.

        Existing files for this ticker are overwritten. The SHA-256 identifies
        the exact exported CSV bytes. Returns None when no snapshot is cached.
        """
        ticker, _, _ = self._select_data_key()
        if self._snapshot_bytes is None:
            return None
        safe_ticker = re.sub(r"[^A-Za-z0-9_.-]", "_", ticker).strip(".")
        safe_ticker = safe_ticker or "ticker"
        directory = Path(output_dir)
        data_path = directory / f"{safe_ticker}_prices.csv"
        metadata_path = directory / f"{safe_ticker}_data_metadata.json"
        metadata = deepcopy(self._snapshot_metadata)
        metadata["csv_filename"] = data_path.name
        metadata["runs"] = deepcopy(self._run_history)
        metadata_text = json.dumps(metadata, indent=2, default=repr) + "\n"
        directory.mkdir(parents=True, exist_ok=True)
        data_path.write_bytes(self._snapshot_bytes)
        metadata_path.write_text(metadata_text, encoding="utf-8")
        return {
            "data_path": str(data_path),
            "metadata_path": str(metadata_path),
            "sha256": metadata["sha256"],
        }

    def run_backtest(
        self,
        strategy_class: Type[TradingStrategy],
        param_grid: List[Dict[str, Any]],
    ) -> pd.DataFrame:
        """Run a grid, recording metric-name collisions as failed parameters.

        Parameters may not overwrite any calculated metric, including
        volatility and requested optional metrics. Valid runs retain their
        existing column names; parameter columns use the first successful run.
        """
        results = []
        parameter_columns = []
        self.last_failures = []
        request_error = None
        try:
            self._select_data_key()
        except ValueError as error:
            request_error = str(error)
        run_record = {
            "strategy": (
                f"{strategy_class.__module__}.{strategy_class.__qualname__}"
            ),
            "param_grid": deepcopy(param_grid),
            "execution_settings": asdict(self.config),
            "analysis_settings": {
                "initial_capital": self.analyzer.config.initial_capital,
                "risk_free_rate": self.analyzer.config.risk_free_rate,
                "optional_metrics": list(self.analyzer.optional_metrics),
            },
        }

        for params in param_grid:
            # Set up strategy with parameters
            try:
                if request_error is not None:
                    raise ValueError(request_error)
                strategy = strategy_class(
                    config=deepcopy(self.config), **deepcopy(params)
                )

                # Load data and execute trades
                snapshot = self._get_price_snapshot()
                strategy.load_data(
                    price_data=snapshot.copy(deep=True),
                    ticker=self._data_key[0],
                )
                strategy.execute_trades()

                # Analyze performance
                metrics = self.analyzer.analyze(strategy.portfolio)
                collisions = sorted(params.keys() & metrics.keys())
                if collisions:
                    raise ValueError(
                        "Strategy parameters collide with calculated metrics: "
                        + ", ".join(collisions)
                    )
                metrics.update(params)  # Include parameters in results
                if not results:
                    parameter_columns = list(params)
                results.append(metrics)

            except Exception as e:
                self.last_failures.append(
                    {
                        "params": deepcopy(params),
                        "error_type": type(e).__name__,
                        "error": str(e),
                    }
                )
                print(f"Error for params {params}: {e}")
                continue

        results_df = pd.DataFrame(results)
        if not results_df.empty:
            columns = (
                parameter_columns
                + [
                    "total_return",
                    "annual_return",
                    "sharpe_ratio",
                    "max_drawdown",
                ]
                + [m for m in self.analyzer.optional_metrics if m in results_df]
            )
            columns = [column for column in columns if column in results_df]
            results_df = results_df[columns].sort_values(
                "sharpe_ratio", ascending=False
            )
        results_df.attrs.update(
            attempted=len(param_grid),
            succeeded=len(results),
            failed=len(self.last_failures),
            failures=deepcopy(self.last_failures),
        )
        if param_grid and self._price_snapshot is not None:
            results_df.attrs["data_sha256"] = self._snapshot_metadata["sha256"]
        run_record["outcome"] = deepcopy(results_df.attrs)
        self._run_history.append(run_record)
        return results_df

    def save_backtest_results(
        self,
        results: pd.DataFrame,
        strategy_name: str,
        output_dir: str = "backtest_results",
    ) -> None:
        """Save backtest results to CSV."""
        if results.empty:
            return
        os.makedirs(output_dir, exist_ok=True)
        results.to_csv(
            os.path.join(
                output_dir, f"{self.ticker}_{strategy_name}_backtest.csv"
            ),
            index=False,
        )
