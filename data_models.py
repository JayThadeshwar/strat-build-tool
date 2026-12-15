"""Immutable instrument identity, dataset metadata, and scalar market bars."""

from dataclasses import dataclass, field
from math import isfinite
from numbers import Real
from types import MappingProxyType
from typing import Any, Hashable, Mapping, Optional

import pandas as pd


@dataclass(frozen=True)
class Instrument:
    """A nonempty symbol and optional currency, exchange, and asset type.

    All fields are strings or None; these labels do not configure execution.
    """

    symbol: str
    currency: Optional[str] = None
    exchange: Optional[str] = None
    asset_type: Optional[str] = None

    def __post_init__(self) -> None:
        if not isinstance(self.symbol, str) or not self.symbol.strip():
            raise ValueError("Instrument symbol must be a non-empty string")
        _validate_labels(self.currency, self.exchange, self.asset_type)


@dataclass(frozen=True)
class DataMetadata:
    """Optional string labels; unknown fields remain None.

    Source, interval, timezone, and price basis are descriptive, without
    adjusting prices or establishing provider facts. Interval never selects an
    annualization factor; non-daily labels require an explicit analysis setting.
    """

    source: Optional[str] = None
    interval: Optional[str] = None
    timezone: Optional[str] = None
    price_basis: Optional[str] = None

    def __post_init__(self) -> None:
        _validate_labels(
            self.source, self.interval, self.timezone, self.price_basis
        )


def _validate_labels(*values: Optional[str]) -> None:
    """Keep descriptive model fields scalar and JSON compatible."""
    if any(
        value is not None and not isinstance(value, str) for value in values
    ):
        raise TypeError("Descriptive fields must be strings or None")


@dataclass(frozen=True)
class OHLCVBar:
    """One observation label with numeric prices and scalar custom features.

    Optional missing market cells become None; close must be finite/positive.
    Extras retain their original names and scalar types in a copied, read-only
    mapping. The timestamp is not a promise of bar availability or fill timing.
    """

    timestamp: pd.Timestamp
    close: float
    open: Optional[float] = None
    high: Optional[float] = None
    low: Optional[float] = None
    volume: Optional[float] = None
    extras: Mapping[Hashable, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.timestamp, pd.Timestamp) or pd.isna(
            self.timestamp
        ):
            raise ValueError(
                "Bar timestamp must be a nonmissing pandas Timestamp"
            )
        for name in ("close", "open", "high", "low", "volume"):
            value = getattr(self, name)
            if pd.api.types.is_scalar(value) and pd.isna(value):
                if name != "close":
                    object.__setattr__(self, name, None)
                    continue
            if not isinstance(value, Real) or isinstance(value, bool):
                raise ValueError(f"Bar {name} must be numeric")
            if name == "close" and (not isfinite(value) or value <= 0):
                raise ValueError("Bar close must be finite and positive")
        extras = dict(self.extras)
        if any(not pd.api.types.is_scalar(value) for value in extras.values()):
            raise ValueError("Bar extras support only scalar values")
        object.__setattr__(self, "extras", MappingProxyType(extras))
