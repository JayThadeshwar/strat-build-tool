"""The runnable example must demonstrate real engine behavior fully offline."""

import runpy
from pathlib import Path

import pytest


def test_offline_module_has_valid_data_audit_and_no_exports(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture,
) -> None:
    """Run the documented module with downloads blocked and an empty output dir."""
    monkeypatch.chdir(tmp_path)
    namespace = runpy.run_module(
        "examples.mean_reversion_with_stop", run_name="__main__"
    )
    prices = namespace["synthetic_prices"]()
    assert len(prices) >= 200
    assert prices.date.is_unique
    assert prices.date.is_monotonic_increasing
    assert (prices[["open", "high", "low", "close"]] > 0).all().all()
    assert (prices.low <= prices[["open", "close"]].min(axis=1)).all()
    assert (prices.high >= prices[["open", "close"]].max(axis=1)).all()
    output = capsys.readouterr().out
    assert "Execution mode: on_bar" in output
    assert "lookback" in output
    assert "every_bar" in output
    assert "total_return" in output
    assert "Final equity:" in output
    assert "ExposureTarget(fraction=0.0)" in output
    assert "protection exit" in output
    assert "price=93.1" in output
    assert "price=90.0" in output
    assert "fee=" in output
    assert "parent=" in output
    assert list(tmp_path.iterdir()) == []
