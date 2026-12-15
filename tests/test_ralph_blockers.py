"""Failure identities distinguish new issues from consecutive repeats."""

import json
from pathlib import Path

from scripts.ralph_state import note_blockers, quality_blockers


def report(identifier, output, *, error=""):
    """Create explicit command diagnostics without running external tools."""
    return {
        "failed_checks": [identifier],
        "checks": [
            {
                "id": identifier,
                "passed": False,
                "stdout": output,
                "stderr": error,
                "returncode": 1,
            }
        ],
    }


def test_distinct_pytest_failures_do_not_exhaust_repeated_blocker_limit():
    """Different failing tests are independent even in the same check."""
    first = report(
        "pytest", "FAILED tests/test_a.py::test_one - assert 1 == 2\n"
    )
    second = report(
        "pytest", "FAILED tests/test_a.py::test_two - ValueError: bad\n"
    )
    keys = [quality_blockers(item, Path("/work")) for item in (first, second)]
    assert keys[0] != keys[1]
    state, task = {"status": "ready"}, {"blockers": {}}
    for current in (keys[0], keys[1], keys[0]):
        assert not note_blockers(state, task, current)
    assert state["status"] == "ready"


def test_pytest_timing_and_other_new_failure_preserve_existing_identity():
    """A persistent failure still stops when another failure is introduced."""
    failure = "FAILED tests/test_a.py::test_one - assert 1 == 2\n"
    first = report("pytest", failure + "1 failed in 0.10s\n")
    second = report(
        "pytest",
        failure
        + "FAILED tests/test_b.py::test_x - bad\n"
        + "2 failed in 9.50s\n",
    )
    state, task = {"status": "ready"}, {"blockers": {}}
    assert not note_blockers(
        state, task, quality_blockers(first, Path("/work"))
    )
    assert note_blockers(state, task, quality_blockers(second, Path("/work")))
    assert state["status"] == "stopped"


def test_pylint_uses_diagnostic_identity_not_statistics_or_line_numbers():
    """A moved warning remains the same issue while another symbol differs."""
    message = {
        "path": "/work/module.py",
        "symbol": "unused-import",
        "message": "Unused import os",
        "line": 3,
    }
    first = report(
        "pylint-runtime",
        json.dumps(
            {
                "messages": [message],
                "statistics": {"score": 9.2},
            }
        ),
    )
    moved = report(
        "pylint-runtime",
        json.dumps(
            {
                "messages": [{**message, "line": 8}],
                "statistics": {"score": 9.4},
            }
        ),
    )
    changed = report(
        "pylint-runtime",
        json.dumps(
            {
                "messages": [
                    {
                        **message,
                        "symbol": "undefined-variable",
                        "message": "Unknown name x",
                    }
                ]
            }
        ),
    )
    assert quality_blockers(first, Path("/work")) == quality_blockers(
        moved, Path("/work")
    )
    assert quality_blockers(first, Path("/work")) != quality_blockers(
        changed, Path("/work")
    )


def test_black_filenames_and_fallback_messages_distinguish_issues():
    """Check names alone cannot collapse unrelated formatter or tool errors."""
    first = report("black", "", error="would reformat /work/a.py\nOh no!\n")
    second = report("black", "", error="would reformat /work/b.py\nOh no!\n")
    assert quality_blockers(first, Path("/work")) != quality_blockers(
        second, Path("/work")
    )
    assert quality_blockers(report("ruff", "undefined x"), Path("/work")) != (
        quality_blockers(report("ruff", "unused y"), Path("/work"))
    )


def test_any_consecutive_issue_stops_even_with_new_companion_failure():
    """Adding another blocker must not mask an existing consecutive repeat."""
    state, task = {"status": "ready"}, {"blockers": {}}
    assert not note_blockers(state, task, ["A"])
    assert note_blockers(state, task, ["A", "B"])
    assert task["blockers"] == {"A": 2, "B": 1}
