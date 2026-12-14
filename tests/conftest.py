"""Shared guards keep unit tests independent of Yahoo Finance availability."""

from typing import NoReturn

import pytest
import yfinance as yf


@pytest.fixture(autouse=True)
def block_market_downloads(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail accidental downloads; loader tests must install an explicit fake."""

    def unexpected_download(*_args: object, **_kwargs: object) -> NoReturn:
        pytest.fail("Live market downloads are forbidden; mock yf.download.")

    monkeypatch.setattr(yf, "download", unexpected_download)
