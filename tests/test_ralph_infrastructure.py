"""Keep missing quality evidence out of implementation and style budgets."""

import json
import subprocess
from pathlib import Path
from unittest.mock import Mock

import pytest

from scripts import ralph
from scripts.ralph_state import Stop, new_task


@pytest.fixture(name="quality_runner")
def controlled_quality_runner(tmp_path, monkeypatch):
    """Keep controller decisions real while replacing all external processes."""
    task = new_task(
        {"id": "one", "branch": "test-one", "depends_on": []}, "# Task"
    )
    task.update(base="base", bootstrapped=True)
    runner = ralph.Runner(
        tmp_path,
        tmp_path / "state",
        {"tasks": [task], "status": "ready", "answers": []},
    )
    process = Mock()
    process.git.return_value = "base"
    process.codex.return_value = {"status": "done", "proposal": None}
    monkeypatch.setattr(ralph, "Processes", lambda *_args: process)
    runner.prepare = Mock(return_value=tmp_path)
    runner.recover_commit = Mock()
    runner.guard = Mock()
    runner.tree_fingerprint = Mock(return_value="tree")
    checks = [
        {
            "id": name,
            "passed": True,
            "returncode": 0,
            "stdout": "",
            "stderr": "",
        }
        for name in (
            "poetry",
            "ruff",
            "ruff-format",
            "pytest",
            "git-diff",
            "black",
            "pylint-runtime",
            "pylint-all",
        )
    ]

    def commands(command, _cwd, **_kwargs):
        if "--json-output" in command:
            report = {
                "passed": False,
                "checks": checks,
                "failed_checks": [c["id"] for c in checks if not c["passed"]],
            }
            Path(command[-1]).write_text(json.dumps(report))
            return subprocess.CompletedProcess(command, 1, "", "")
        return subprocess.CompletedProcess(command, 0, "", "")

    process.run.side_effect = commands
    return runner, task, process, checks


@pytest.mark.parametrize(
    "identifier,details",
    [
        ("pylint-runtime", {"returncode": 0, "error": "Invalid Pylint JSON"}),
        ("pylint-runtime", {"returncode": 32}),
        ("black", {"returncode": None, "stderr": "tool missing"}),
        ("pytest", {"returncode": -9}),
        ("pytest", {"returncode": 2, "stdout": "KeyboardInterrupt"}),
        ("pytest", {"returncode": 4, "stderr": "ERROR: invalid arguments"}),
        ("git-diff", {"returncode": 128, "stderr": "fatal: bad revision"}),
        ("version-pylint", {"returncode": 1}),
        ("scope", {"returncode": 1}),
        ("interpreter", {"returncode": 1}),
    ],
)
def test_unavailable_quality_evidence_stops_without_retry(
    quality_runner, identifier, details
):
    """Infrastructure errors stop after one model call without granting style."""
    runner, task, process, checks = quality_runner
    failed = next((c for c in checks if c["id"] == identifier), None)
    if failed is None:
        failed = {"id": identifier}
        checks.append(failed)
    failed.update(passed=False, **details)
    with pytest.raises(Stop, match="infrastructure"):
        runner.run()
    assert process.codex.call_count == 1
    assert task["normal_attempts"] == 1
    assert task["style_attempts"] == 0
    assert task["style_only"] is False
    assert runner.state["status"] == "stopped"
    assert task["quality"]["failed_checks"] == [identifier]


@pytest.mark.parametrize(
    "identifier,code,style,output",
    [
        ("pylint-runtime", 16, True, ""),
        ("pytest", 1, False, ""),
        ("git-diff", 2, False, "new.md:1: trailing whitespace."),
        (
            "pytest",
            2,
            False,
            "ERROR collecting test.py\nInterrupted: 1 error during collection",
        ),
    ],
)
def test_source_diagnostics_remain_repairable(
    quality_runner, identifier, code, style, output
):
    """Real lint and assertion failures retain their existing repair path."""
    runner, task, process, checks = quality_runner
    failed = next(c for c in checks if c["id"] == identifier)
    failed.update(passed=False, returncode=code, score=9.5, stdout=output)
    assert runner.attempt(task, process, runner.repository) is False
    assert process.codex.call_count == 1
    assert task["normal_attempts"] == 1
    assert task["style_only"] is style


@pytest.mark.parametrize(
    "identifier,output",
    [
        ("git-diff", "new.md:1: trailing whitespace.\n+text \n"),
        (
            "pytest",
            "ERROR collecting test_broken.py\n"
            "Interrupted: 1 error during collection",
        ),
    ],
)
def test_source_exit_two_clears_verification_for_implementation_repair(
    quality_runner, identifier, output
):
    """Source errors release the checkpoint so the next attempt can fix code."""
    runner, task, process, checks = quality_runner
    failed = next(check for check in checks if check["id"] == identifier)
    failed.update(passed=False, returncode=2, stdout=output, stderr="")
    assert runner.attempt(task, process, runner.repository) is False
    assert process.codex.call_count == 1
    assert task["normal_attempts"] == 1
    assert task["style_only"] is False
    assert "pending_verification" not in task
