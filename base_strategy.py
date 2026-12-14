"""Configure strategies, validate price data, and execute portfolio returns."""

import logging
import os
from dataclasses import dataclass
from math import isfinite
from typing import Dict, Optional

import numpy as np
import pandas as pd
import yfinance as yf

from exposure import allocate_portfolio
from metric_math import calculate_required_metrics, validate_portfolio

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


@dataclass
class TradingConfig:
    """Simulation settings with proportional or fixed-cash exposure."""

    initial_capital: float = 100000.0  # Starting capital
    transaction_cost_bps: float = 0.1  # Cost per trade in basis points
    risk_free_rate: float = 0.02  # Annual risk-free rate for Sharpe ratio
    stake: Optional[float] = None  # None allocates all initial capital.
    exposure_mode: str = "proportional"

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Reject invalid capital, allocation, costs, and annual rates."""
        if not isfinite(self.initial_capital) or self.initial_capital <= 0:
            raise ValueError("initial_capital must be finite and positive")
        if self.stake is not None and (
            not isfinite(self.stake)
            or not 0 <= self.stake <= self.initial_capital
        ):
            raise ValueError("stake must be finite and between 0 and capital")
        if (
            not isfinite(self.transaction_cost_bps)
            or self.transaction_cost_bps < 0
        ):
            raise ValueError(
                "transaction_cost_bps must be finite and nonnegative"
            )
        if not isfinite(self.risk_free_rate):
            raise ValueError("risk_free_rate must be finite")
        if self.exposure_mode not in ("proportional", "fixed_cash"):
            raise ValueError(
                "exposure_mode must be 'proportional' or 'fixed_cash'"
            )

    @property
    def allocation(self) -> float:
        """Return the initial-capital fraction used by proportional mode."""
        self.validate()
        return 1.0 if self.stake is None else self.stake / self.initial_capital


class TradingStrategy:
    """Base class for trading strategies."""

    def __init__(self, config: Optional[TradingConfig] = None):
        self.config = config if config else TradingConfig()
        self.portfolio = pd.DataFrame()
        self.metrics = {}

    def load_data(
        self,
        price_data: pd.DataFrame = None,
        ticker: str = None,
        start: str = None,
        end: str = None,
    ) -> None:
        """Load and validate price data from DataFrame or Yahoo Finance."""
        if price_data is not None:
            # Use provided DataFrame
            if not {"date", "close"}.issubset(price_data.columns):
                raise ValueError("Data must have 'date' and 'close' columns")
            self.price_data = price_data.set_index("date").sort_index()
            self._validate_data(self.price_data, ticker or "provided_data")
        elif ticker and start and end:
            # Validate ticker
            if not isinstance(ticker, str) or not ticker.strip():
                raise ValueError("Ticker must be a non-empty string")

            # Fetch data from Yahoo Finance
            try:
                # Ensure ticker is uppercase and stripped
                ticker = ticker.strip().upper()
                df = yf.download(
                    ticker,
                    start=start,
                    end=end,
                    progress=False,
                    auto_adjust=True,
                )
                if df.empty:
                    raise ValueError(f"No data retrieved for ticker {ticker}")

                # Flatten MultiIndex columns if present
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.get_level_values(0)

                # Prepare data in required format
                self.price_data = pd.DataFrame(
                    {"date": df.index, "close": df["Close"]}
                )
                self.price_data["date"] = pd.to_datetime(
                    self.price_data["date"]
                )
                self.price_data = self.price_data.set_index("date").sort_index()

                # Validate fetched data
                self._validate_data(self.price_data, ticker)

            except Exception as error:
                raise ValueError(
                    f"Failed to fetch data from Yahoo Finance: {error}"
                ) from error
        else:
            raise ValueError(
                "Must provide either price_data or ticker "
                "with start and end dates"
            )

    def _validate_data(self, data: pd.DataFrame, ticker: str) -> None:
        """Perform pre-checks and sanity validation on price data."""
        min_data_points = 200  # Enough for long moving averages
        if len(data) < min_data_points:
            raise ValueError(
                f"Insufficient data for {ticker}: {len(data)} points, "
                f"minimum {min_data_points} required"
            )

        # Check for non-negative prices
        if (data["close"] <= 0).any():
            raise ValueError(
                f"Invalid data for {ticker}: Negative or zero prices detected"
            )

        # Check for missing values
        nan_count = data["close"].isna().sum()
        nan_percentage = nan_count / len(data) * 100
        if nan_percentage > 5:
            raise ValueError(
                f"Excessive missing data for {ticker}: "
                f"{nan_percentage:.2f}% NaN values"
            )
        if nan_count > 0:
            logger.warning(
                "Minor missing data for %s: %s NaN values, "
                "filling with forward fill",
                ticker,
                nan_count,
            )
            data["close"] = data["close"].ffill()

        # Check date continuity (no large gaps)
        date_diffs = data.index.to_series().diff().dt.days
        if len(date_diffs) > 1 and date_diffs[1:].max() > 5:
            logger.warning(
                "Large gaps detected in %s data: Max gap %s days",
                ticker,
                date_diffs.max(),
            )

        # Check for extreme outliers (price changes > 50% in one day)
        daily_returns = data["close"].pct_change()
        extreme_moves = daily_returns[abs(daily_returns) > 0.5]

        if not extreme_moves.empty:
            extreme_dates = extreme_moves.index.strftime("%Y-%m-%d").tolist()
            logger.warning(
                "Extreme price movements detected for %s: "
                "%s days with >50%% change. Dates: %s",
                ticker,
                len(extreme_moves),
                extreme_dates,
            )

    def generate_signals(self) -> pd.Series:
        """Generate target exposures (1: long, -1: short, 0: flat)."""
        raise NotImplementedError("Must implement generate_signals")

    def execute_trades(self) -> None:
        """Apply delayed exposure and costs using the selected exposure mode.

        Row zero is a flat starting-capital observation. Later returns include
        the fee for entering, exiting, or reversing exposure. Cash earns zero.
        Unit columns retain the full-allocation path for stake comparisons.

        Raises:
            ValueError: Prices/signals or the resulting equity are invalid.
        """
        if not hasattr(self, "price_data"):
            raise ValueError("No price data loaded")
        self.config.validate()
        prices = self.price_data["close"]
        if (
            prices.empty
            or not pd.api.types.is_numeric_dtype(prices.dtype)
            or prices.isna().any()
            or not np.isfinite(prices).all()
            or (prices <= 0).any()
        ):
            raise ValueError("Execution prices must be finite and positive")
        signals = self.generate_signals()
        if (
            not isinstance(signals, pd.Series)
            or not signals.index.equals(prices.index)
            or not pd.api.types.is_numeric_dtype(signals.dtype)
            or signals.isna().any()
            or not np.isfinite(signals).all()
            or (signals.abs() > 1).any()
        ):
            raise ValueError(
                "Signals must be finite, aligned, and between -1 and 1"
            )
        returns = prices.pct_change(fill_method=None).fillna(0)
        # Unsigned signals must support negative changes when exiting a trade.
        unit_position = signals.astype(float).shift(1, fill_value=0)
        turnover = unit_position.diff().fillna(0).abs()
        unit_returns = (
            unit_position * returns
            - turnover * self.config.transaction_cost_bps / 10000
        )
        portfolio = pd.DataFrame(index=prices.index)
        portfolio["signal"] = signals
        portfolio["market_returns"] = returns
        portfolio["unit_position"] = unit_position
        portfolio["unit_strategy_returns"] = unit_returns
        accounting = allocate_portfolio(
            unit_returns,
            unit_position,
            self.config.initial_capital,
            (
                self.config.initial_capital
                if self.config.stake is None
                else self.config.stake
            ),
            self.config.exposure_mode,
        )
        for column in accounting:
            portfolio[column] = accounting[column]
        validate_portfolio(portfolio, self.config.initial_capital)
        self.portfolio = portfolio
        self.metrics = {}

    def calculate_metrics(self) -> Dict[str, float]:
        """Calculate shared metrics while retaining the legacy return key."""
        if self.portfolio.empty:
            raise ValueError("No portfolio data available")
        self.config.validate()
        metrics = calculate_required_metrics(
            self.portfolio,
            self.config.initial_capital,
            self.config.risk_free_rate,
        )
        metrics["cumulative_return"] = metrics.pop("total_return")
        self.metrics = metrics
        return self.metrics

    def save_results(self, output_dir: str = "results") -> None:
        """Save portfolio and metrics to CSV."""
        if self.portfolio.empty:
            return
        os.makedirs(output_dir, exist_ok=True)
        self.portfolio.to_csv(os.path.join(output_dir, "portfolio.csv"))
        pd.DataFrame([self.metrics]).to_csv(
            os.path.join(output_dir, "metrics.csv"), index=False
        )
