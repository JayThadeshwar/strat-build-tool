"""Run parameter grids with shared price snapshots and explicit run outcomes."""

import hashlib
import json
import os
import re
from copy import deepcopy
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Type, Union

import pandas as pd
import yfinance as yf

from base_strategy import TradingConfig, TradingStrategy, resolve_instrument
from data_models import DataMetadata, Instrument
from event_execution import EventEngine
from event_strategy import (
    EventConfig,
    EventDrivenStrategy,
    ExecutionMode,
    RebalancePolicy,
    StopActivationPolicy,
    StopConflictPolicy,
    StopRebasePolicy,
)
from metric_math import resolve_annualization
from performance import PerformanceAnalyzer
from trading_ledger import AuditRecord


class Backtester:
    """Evaluate single-instrument grids against one owned snapshot.

    A keyword-only price_data frame takes precedence over ticker/start/end and
    is copied at construction, then validated lazily. Optional Instrument and
    DataMetadata models describe the input without changing execution. Existing
    positional Yahoo calls retain their order and defaults.
    periods_per_year explicitly selects annualization; declared non-daily
    intervals require it. Absent/daily context retains legacy 252 when omitted.
    """

    def __init__(
        self,
        ticker: Optional[str] = None,
        start: Optional[str] = None,
        end: Optional[str] = None,
        initial_cash: float = 100000.0,
        stake: float = 50000.0,
        commission: float = 0.001,
        optional_metrics: List[str] = None,
        *,
        exposure_mode: str = "proportional",
        price_data: Optional[pd.DataFrame] = None,
        instrument: Optional[Instrument] = None,
        metadata: Optional[DataMetadata] = None,
        periods_per_year: Optional[float] = None,
    ):
        self._provided_data = (
            price_data.copy(deep=True) if price_data is not None else None
        )
        self._input_instrument = deepcopy(instrument)
        if metadata is not None and not isinstance(metadata, DataMetadata):
            raise TypeError("metadata must be DataMetadata")
        self._input_metadata = deepcopy(metadata)
        self.instrument = resolve_instrument(ticker, instrument)
        self.metadata = (
            deepcopy(metadata) if metadata is not None else DataMetadata()
        )
        self.ticker = ticker
        self.start = start
        self.end = end
        self.config = TradingConfig(
            initial_capital=initial_cash,
            transaction_cost_bps=commission * 10000,
            stake=stake,
            exposure_mode=exposure_mode,
            periods_per_year=periods_per_year,
        )
        self._run_portfolios: List[Optional[pd.DataFrame]] = []
        self._run_journals: List[Tuple[AuditRecord, ...]] = []
        self.last_failures: List[Dict[str, Any]] = []
        self.refresh_data()
        self.stake = stake
        self.analyzer = PerformanceAnalyzer(
            initial_cash,
            stake,
            commission,
            optional_metrics=optional_metrics,
            exposure_mode=exposure_mode,
            periods_per_year=periods_per_year,
        )

    @property
    def run_portfolios(self) -> Tuple[Optional[pd.DataFrame], ...]:
        """Copy successful portfolios in latest grid attempt order.

        Failed attempts have None. results.attrs['run_indices'] maps sorted
        summary rows to these attempt indices. Capture copies before a new grid.
        """
        return tuple(
            frame.copy(deep=True) if frame is not None else None
            for frame in self._run_portfolios
        )

    @property
    def run_journals(self) -> Tuple[Tuple[AuditRecord, ...], ...]:
        """Immutable event audits in attempt order, including failed runs.

        Vectorized attempts and failures before engine creation have empty
        tuples. A callback failure retains its audit but no successful portfolio.
        """
        return tuple(self._run_journals)

    def refresh_data(self) -> None:
        """Discard cached prices and errors; the next nonempty grid reloads."""
        self._data_key: Optional[Tuple[str, str, str]] = None
        self._price_snapshot: Optional[pd.DataFrame] = None
        self._snapshot_bytes: Optional[bytes] = None
        self._data_error: Optional[str] = None
        self._snapshot_metadata: Dict[str, Any] = {}
        self._run_history: List[Dict[str, Any]] = []
        self.metadata = (
            deepcopy(self._input_metadata)
            if self._input_metadata is not None
            else DataMetadata()
        )

    def _select_data_key(self) -> Tuple[str, str, str]:
        """Select the current normalized request without downloading data."""
        try:
            instrument = resolve_instrument(self.ticker, self._input_instrument)
            if self._provided_data is None and not (
                instrument and self.start and self.end
            ):
                raise ValueError(
                    "Must provide either price_data or ticker "
                    "with start and end dates"
                )
        except (ValueError, TypeError):
            self.refresh_data()
            raise
        self.instrument = instrument
        label = (
            instrument.symbol.strip().upper() if instrument else "provided_data"
        )
        key = (label, str(self.start), str(self.end))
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
                loader.load_data(
                    price_data=self._provided_data,
                    ticker=self.ticker,
                    start=self.start,
                    end=self.end,
                    instrument=self._input_instrument,
                    metadata=self._input_metadata,
                )
                self.instrument = deepcopy(loader.instrument)
                self.metadata = deepcopy(loader.metadata)
                snapshot = loader.price_data.reset_index().copy(deep=True)
                supplied = self._provided_data is not None
                csv_bytes = snapshot.to_csv(
                    index=False, lineterminator="\n", float_format="%.17g"
                ).encode("utf-8")
                provider_options = {} if supplied else {"auto_adjust": True}
                identity = asdict(self.instrument) if self.instrument else None
                self._snapshot_metadata = {
                    "ticker": ticker,
                    "requested_start": None if self.start is None else start,
                    "requested_end": None if self.end is None else end,
                    "actual_start": snapshot["date"].iloc[0].isoformat(),
                    "actual_end": snapshot["date"].iloc[-1].isoformat(),
                    "row_count": len(snapshot),
                    "retrieved_at": datetime.now(timezone.utc).isoformat(),
                    "source": "provided_data" if supplied else "yfinance",
                    "provider": None if supplied else "yfinance",
                    "provider_version": None if supplied else yf.__version__,
                    "provider_options": provider_options,
                    "provider_interval": None if supplied else "1d",
                    "provider_price_basis": None if supplied else "adjusted",
                    "instrument": identity,
                    "metadata": asdict(self.metadata),
                    "columns": [
                        {"name": name, "dtype": str(dtype)}
                        for name, dtype in snapshot.dtypes.items()
                    ],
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
        strategy_class: Union[Type[TradingStrategy], Type[EventDrivenStrategy]],
        param_grid: List[Dict[str, Any]],
        *,
        execution_mode: ExecutionMode = ExecutionMode.VECTORIZED,
        rebalance_policy: RebalancePolicy = RebalancePolicy.EVERY_BAR,
        stop_conflict_policy: StopConflictPolicy = StopConflictPolicy.STOP_FIRST,
        stop_activation_policy: StopActivationPolicy = StopActivationPolicy.AFTER_FILL,
        stop_rebase_policy: StopRebasePolicy = StopRebasePolicy.KEEP_PRICE,
    ) -> pd.DataFrame:
        """Run a grid, recording metric-name collisions as failed parameters.

        Parameters may not overwrite any calculated metric, including
        volatility and requested optional metrics. Valid runs retain their
        existing column names; parameter columns use the first successful run.

        execution_mode must be an ExecutionMode enum. Omission preserves the
        vectorized route. Wrong strategy contracts fail before loading data.
        ON_BAR uses next-open targets and the explicit event policies. Legacy
        stake/exposure_mode do not scale event targets. There is no fallback.
        """
        if not isinstance(execution_mode, ExecutionMode):
            raise TypeError("execution_mode must be an ExecutionMode")
        for name, value, enum_class in (
            ("rebalance_policy", rebalance_policy, RebalancePolicy),
            ("stop_conflict_policy", stop_conflict_policy, StopConflictPolicy),
            (
                "stop_activation_policy",
                stop_activation_policy,
                StopActivationPolicy,
            ),
            ("stop_rebase_policy", stop_rebase_policy, StopRebasePolicy),
        ):
            if not isinstance(value, enum_class):
                raise TypeError(f"{name} must be a {enum_class.__name__}")
        event_config = (
            EventConfig(
                initial_capital=self.config.initial_capital,
                transaction_cost_bps=self.config.transaction_cost_bps,
                risk_free_rate=self.config.risk_free_rate,
                periods_per_year=self.config.periods_per_year,
                rebalance_policy=rebalance_policy,
                stop_conflict_policy=stop_conflict_policy,
                stop_activation_policy=stop_activation_policy,
                stop_rebase_policy=stop_rebase_policy,
            )
            if execution_mode is ExecutionMode.ON_BAR
            else None
        )
        selected_config = (
            event_config
            if execution_mode is ExecutionMode.ON_BAR
            else self.config
        )
        self._run_portfolios = [None] * len(param_grid)
        self._run_journals = [()] * len(param_grid)
        successful_attempts = []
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
            "execution_mode": execution_mode.value,
            "execution_settings": (
                {
                    **asdict(event_config),
                    "rebalance_policy": rebalance_policy.value,
                    "stop_conflict_policy": stop_conflict_policy.value,
                    "stop_activation_policy": stop_activation_policy.value,
                    "stop_rebase_policy": stop_rebase_policy.value,
                }
                if execution_mode is ExecutionMode.ON_BAR
                else asdict(self.config)
            ),
            "analysis_settings": {
                "initial_capital": self.analyzer.config.initial_capital,
                "risk_free_rate": self.analyzer.config.risk_free_rate,
                "optional_metrics": list(self.analyzer.optional_metrics),
                "periods_per_year": None,
                "interval": self.metadata.interval,
                "annualization_legacy_default": None,
            },
        }

        for attempt_index, params in enumerate(param_grid):
            engine = None
            # Set up strategy with parameters
            try:
                if execution_mode is ExecutionMode.ON_BAR:
                    if not issubclass(strategy_class, EventDrivenStrategy):
                        raise TypeError(
                            "ON_BAR requires an EventDrivenStrategy subclass"
                        )
                elif not issubclass(strategy_class, TradingStrategy):
                    raise TypeError(
                        "VECTORIZED requires a TradingStrategy subclass"
                    )
                if request_error is not None:
                    raise ValueError(request_error)
                strategy = strategy_class(
                    config=deepcopy(selected_config), **deepcopy(params)
                )

                # Load data and execute trades
                snapshot = self._get_price_snapshot()
                run_record["analysis_settings"].update(
                    interval=self.metadata.interval
                )
                settings = resolve_annualization(
                    self.config.periods_per_year,
                    interval=self.metadata.interval,
                )
                run_record["analysis_settings"].update(settings)
                symbol = (
                    self.instrument.symbol.strip().upper()
                    if self.instrument
                    else None
                )
                if execution_mode is ExecutionMode.ON_BAR:
                    engine = EventEngine(
                        event_config, self.instrument, self.metadata
                    )
                    portfolio = engine.run(strategy, snapshot.set_index("date"))
                else:
                    strategy._load_snapshot(
                        snapshot, symbol, self.instrument, self.metadata
                    )
                    strategy.execute_trades()
                    portfolio = strategy.portfolio

                # Custom executors may not attach context. Preserve recorded
                # assumptions and reject disagreement with this grid's factor.
                recorded = portfolio.attrs.get("analysis_settings")
                resolve_annualization(
                    settings["periods_per_year"],
                    interval=self.metadata.interval,
                    recorded=recorded,
                )
                portfolio.attrs["analysis_settings"] = (
                    resolve_annualization(
                        None, interval=self.metadata.interval, recorded=recorded
                    )
                    if recorded and "periods_per_year" in recorded
                    else dict(settings)
                )

                # Analyze performance
                run_record["analysis_settings"].update(
                    resolve_annualization(
                        self.analyzer.config.periods_per_year,
                        recorded=portfolio.attrs["analysis_settings"],
                    )
                )
                metrics = self.analyzer.analyze(portfolio)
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
                successful_attempts.append(attempt_index)
                self._run_portfolios[attempt_index] = portfolio.copy(deep=True)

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
            finally:
                if engine is not None:
                    self._run_journals[attempt_index] = engine.journal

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
            run_indices=[
                successful_attempts[index] for index in results_df.index
            ],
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
        label = self.ticker or (
            self.instrument.symbol if self.instrument else "provided_data"
        )
        results.to_csv(
            os.path.join(
                output_dir,
                f"{label}_{strategy_name}_backtest.csv",
            ),
            index=False,
        )
