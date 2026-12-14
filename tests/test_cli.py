"""Verify exposure selection without market downloads or CSV output."""

import runpy
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pandas as pd
import pytest

import main


@pytest.mark.parametrize(
    ("arguments", "expected"),
    [
        ([], "proportional"),
        (["--exposure-mode", "proportional"], "proportional"),
        (["--exposure-mode", "fixed_cash"], "fixed_cash"),
    ],
)
def test_parser_selects_requested_mode_or_compounding_default(
    arguments: list[str], expected: str
) -> None:
    """No arguments preserve compounding; both explicit choices are accepted."""
    assert main.parse_args(arguments).exposure_mode == expected


def test_invalid_exposure_mode_is_rejected(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Unknown modes fail with usage guidance instead of silently defaulting."""
    with pytest.raises(SystemExit) as error:
        main.parse_args(["--exposure-mode", "unsupported"])

    assert error.value.code == 2
    assert "invalid choice" in capsys.readouterr().err


def test_help_describes_both_modes_without_starting_backtests(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Help is available offline and explains the exposure choices."""

    def unexpected_backtest(**_kwargs: Any) -> None:
        pytest.fail("Help must exit before constructing a backtester")

    monkeypatch.setattr(main, "Backtester", unexpected_backtest)
    with pytest.raises(SystemExit) as error:
        main.main(["--help"])

    assert error.value.code == 0
    output = capsys.readouterr().out
    assert "proportional" in output
    assert "fixed_cash" in output
    assert "--exposure-mode" in output


@pytest.mark.parametrize(
    ("arguments", "expected", "label"),
    [
        ([], "proportional", "Proportional / Compounding Exposure"),
        (
            ["--exposure-mode", "fixed_cash"],
            "fixed_cash",
            "Fixed Cash Exposure",
        ),
    ],
)
def test_main_forwards_mode_and_displays_its_meaning(
    arguments: list[str],
    expected: str,
    label: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Both example grids use the same configured mode with a readable label."""
    constructor_arguments = []
    grid_calls = []
    runner = SimpleNamespace(save_data_snapshot=lambda: None)

    def fake_backtester(**kwargs: Any) -> object:
        constructor_arguments.append(kwargs)
        return runner

    def fake_grid(
        backtester: object,
        _strategy_class: object,
        strategy_name: str,
        _param_grid: list[dict[str, int]],
    ) -> None:
        grid_calls.append((backtester, strategy_name))

    monkeypatch.setattr(main, "Backtester", fake_backtester)
    monkeypatch.setattr(main, "run_strategy_backtest", fake_grid)
    main.main(arguments)

    assert len(constructor_arguments) == 1
    assert constructor_arguments[0]["exposure_mode"] == expected
    assert grid_calls == [(runner, "SimpleMAStrategy"), (runner, "EMAStrategy")]
    assert f"Exposure mode: {label}" in capsys.readouterr().out


@pytest.fixture(name="fake_runner_factory")
def make_fake_runner_factory() -> Any:
    """Build offline runners with explicit full, partial, and failed grids."""

    class FakeRunner:
        """Simulate grid outcomes and record exports for CLI assertions."""

        def __init__(
            self,
            outcomes: tuple[str, str],
            *,
            export_error: bool = False,
            snapshot_error: bool = False,
            snapshot_available: bool = True,
        ) -> None:
            self.ticker = "AAPL"
            self.outcomes = iter(outcomes)
            self.export_error = export_error
            self.exports = []
            self.snapshot_calls = []
            self.snapshot_error = snapshot_error
            self.snapshot_available = snapshot_available
            self.grids_run = 0
            self.analyzer = type("Analyzer", (), {"optional_metrics": []})()

        def run_backtest(self, _strategy: object, grid: list[dict]) -> Any:
            """Return the next prescribed grid outcome and failure details."""
            self.grids_run += 1
            outcome = next(self.outcomes)
            if outcome == "raise":
                raise ValueError("invalid run")
            count = len(grid)
            successful = count if outcome == "success" else max(count - 1, 0)
            if outcome == "empty":
                successful = 0
            rows = [
                {
                    **params,
                    "total_return": 0.1,
                    "annual_return": 0.2,
                    "sharpe_ratio": 1.5,
                    "max_drawdown": -0.05,
                }
                for params in grid[:successful]
            ]
            results = pd.DataFrame(rows)
            results.attrs.update(
                attempted=count,
                succeeded=successful,
                failed=count - successful,
                failures=[
                    {
                        "params": params,
                        "error": "exposure exceeds equity",
                        "error_type": "ValueError",
                    }
                    for params in grid[successful:]
                ],
            )
            return results

        def save_backtest_results(self, results: Any, name: str) -> None:
            """Record an export or simulate a filesystem failure."""
            if self.export_error:
                raise OSError("disk full")
            self.exports.append((name, results.copy()))

        def save_data_snapshot(self) -> Any:
            """Record snapshot timing and return the configured result."""
            self.snapshot_calls.append(self.grids_run)
            if self.snapshot_error:
                raise OSError("snapshot directory is read-only")
            if not self.snapshot_available:
                return None
            return {
                "data_path": "backtest_results/prices.csv",
                "metadata_path": "backtest_results/prices.json",
                "sha256": "a" * 64,
            }

    return FakeRunner


@pytest.mark.parametrize(
    ("outcomes", "expected_status", "export_count"),
    [
        (("success", "success"), 0, 2),
        (("empty", "success"), 1, 1),
        (("empty", "empty"), 1, 0),
        (("raise", "success"), 1, 1),
    ],
)
def test_main_reports_failure_unless_both_requested_grids_complete(
    outcomes: tuple[str, str],
    expected_status: int,
    export_count: int,
    fake_runner_factory: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Success means every requested configuration completed and exported."""
    runner = fake_runner_factory(outcomes)
    monkeypatch.setattr(main, "Backtester", lambda **kwargs: runner)

    assert main.main([]) == expected_status
    assert len(runner.exports) == export_count


def test_partial_grid_exports_successes_but_returns_failure(
    fake_runner_factory: Any,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A useful subset is exported without disguising incomplete execution."""
    runner = fake_runner_factory(("partial", "success"))
    monkeypatch.setattr(main, "Backtester", lambda **kwargs: runner)

    assert main.main([]) == 1
    assert len(runner.exports) == 2
    assert len(runner.exports[0][1]) == 7
    output = capsys.readouterr().out
    assert "partial" in output.lower()
    assert "7/8" in output
    assert "exposure exceeds equity" in output


def test_export_failure_returns_failure_without_uncaught_exception(
    fake_runner_factory: Any,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Successful calculations cannot mask an unsuccessful export."""
    runner = fake_runner_factory(("success", "success"), export_error=True)
    monkeypatch.setattr(main, "Backtester", lambda **kwargs: runner)

    assert main.main([]) == 1
    assert "disk full" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("outcomes", "expected_status"),
    [(("success", "success"), 0), (("empty", "empty"), 1)],
)
def test_script_entrypoint_exits_with_main_status(
    outcomes: tuple[str, str],
    expected_status: int,
    fake_runner_factory: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The real __main__ path exposes its status to shell callers offline."""
    runner = fake_runner_factory(outcomes)
    monkeypatch.setattr("backtester.Backtester", lambda **kwargs: runner)
    monkeypatch.setattr("sys.argv", ["main.py"])

    with pytest.raises(SystemExit) as error:
        runpy.run_path(main.__file__, run_name="__main__")

    assert error.value.code == expected_status


def test_best_parameters_preserve_fractional_and_text_values(
    fake_runner_factory: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    """Reporting handles actual parameter keys without integer coercion."""
    runner = fake_runner_factory(("success", "success"))
    results = main.run_strategy_backtest(
        runner, object, "Custom", [{"threshold": 0.25, "label": "trend"}]
    )

    assert results is not None
    output = capsys.readouterr().out
    assert "Threshold: 0.25" in output
    assert "Label: trend" in output


@pytest.mark.parametrize("first_grid", ["success", "partial"])
def test_snapshot_saved_once_after_both_grids_and_reported(
    first_grid: str,
    fake_runner_factory: Any,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """One reproducibility artifact accompanies both full and partial runs."""
    runner = fake_runner_factory((first_grid, "success"))
    monkeypatch.setattr(main, "Backtester", lambda **kwargs: runner)

    status = main.main([])

    assert runner.snapshot_calls == [2]
    assert status == (0 if first_grid == "success" else 1)
    output = capsys.readouterr().out
    assert "backtest_results/prices.csv" in output
    assert "backtest_results/prices.json" in output
    assert "a" * 64 in output


def test_snapshot_export_failure_makes_successful_grids_fail(
    fake_runner_factory: Any,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A failed source-data export is visible and gives a nonzero exit."""
    runner = fake_runner_factory(("success", "success"), snapshot_error=True)
    monkeypatch.setattr(main, "Backtester", lambda **kwargs: runner)

    assert main.main([]) == 1
    assert runner.snapshot_calls == [2]
    assert "snapshot directory is read-only" in capsys.readouterr().out


def test_no_cached_snapshot_does_not_report_nonexistent_files(
    fake_runner_factory: Any,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Failed downloads leave no snapshot; the exporter may return None."""
    runner = fake_runner_factory(("empty", "empty"), snapshot_available=False)
    monkeypatch.setattr(main, "Backtester", lambda **kwargs: runner)

    assert main.main([]) == 1
    assert runner.snapshot_calls == [2]
    assert "prices.csv" not in capsys.readouterr().out


def test_real_cli_download_failure_exits_one_and_fetches_only_once(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A failed provider request fails both grids without retrying 16 times."""
    calls = []

    def fail_download(*_args: object, **kwargs: object) -> None:
        calls.append(kwargs)
        raise ConnectionError("offline provider failure")

    monkeypatch.setattr("base_strategy.yf.download", fail_download)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["main.py"])
    with pytest.raises(SystemExit) as error:
        runpy.run_path(main.__file__, run_name="__main__")

    assert error.value.code == 1
    assert len(calls) == 1
    assert calls[0]["auto_adjust"] is True
    output = capsys.readouterr().out
    assert output.count("0/8 configurations succeeded; 8 failed") == 2
    assert "Backtesting incomplete" in output
    assert not (tmp_path / "backtest_results").exists()
