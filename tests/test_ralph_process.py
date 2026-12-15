"""Verify real subprocess boundaries without contacting Codex or a remote."""

import json
import sys
import time
from pathlib import Path

import pytest

from scripts.ralph_process import (
    IMPLEMENTATION_SCHEMA,
    REVIEW_SCHEMA,
    Processes,
    validate_response,
)
from scripts.ralph_state import Stop


@pytest.fixture
def process_runner(tmp_path):
    """Provide a real process adapter with its task clock already running."""
    task = {"id": "process-check", "elapsed": 0, "active_since": time.time()}
    return Processes(tmp_path / "state", task)


def test_process_logs_actual_output_and_exit_status(process_runner, tmp_path):
    """A failed child remains observable even when the caller handles failure."""
    result = process_runner.run(
        [
            sys.executable,
            "-c",
            "import sys; print('evidence'); "
            "print('failure detail', file=sys.stderr); sys.exit(7)",
        ],
        tmp_path,
        check=False,
    )
    assert result.returncode == 7
    report = json.loads(next(process_runner.log_dir.glob("*.json")).read_text())
    assert report["returncode"] == 7
    assert report["stdout"] == "evidence\n"
    assert report["stderr"] == "failure detail\n"


def test_failed_command_cannot_satisfy_gate(process_runner, tmp_path):
    """Nonzero command completion stops the task by default."""
    with pytest.raises(Stop, match="Command failed"):
        process_runner.run(
            [sys.executable, "-c", "raise SystemExit(3)"], tmp_path
        )


def test_task_deadline_interrupts_real_child(process_runner, tmp_path):
    """A child exceeding the remaining task budget is killed and recorded."""
    process_runner.task["elapsed"] = 3599.5
    process_runner.task["active_since"] = time.time()
    with pytest.raises(Stop, match="time budget"):
        process_runner.run(
            [sys.executable, "-c", "import time; time.sleep(30)"], tmp_path
        )
    reports = [
        json.loads(path.read_text())
        for path in process_runner.log_dir.glob("*.json")
    ]
    assert any(report.get("interrupted") is True for report in reports)


@pytest.mark.parametrize(
    "response",
    [
        {
            "approved": "true",
            "reason": "done",
            "findings": [],
            "blocker_ids": [],
        },
        {
            "approved": True,
            "reason": "done",
            "findings": [1],
            "blocker_ids": [],
        },
        {"approved": True, "reason": "done", "blocker_ids": []},
        {
            "approved": True,
            "reason": "done",
            "findings": [],
            "blocker_ids": [],
            "extra": 1,
        },
    ],
)
def test_review_output_requires_exact_typed_fields(response):
    """A successful model process cannot turn malformed output into approval."""
    with pytest.raises(Stop, match="Malformed"):
        validate_response(response, REVIEW_SCHEMA)


def test_implementation_output_rejects_unknown_status():
    """Only the controller's declared response states are accepted."""
    with pytest.raises(Stop, match="value"):
        validate_response(
            {
                "status": "success",
                "summary": "done",
                "blocker": "",
                "tdd": "red then green",
                "plan": "Small task; no plan needed.",
                "utilities": "No duplicate helpers.",
                "bugs": "No qualifying findings.",
                "proposal": None,
            },
            IMPLEMENTATION_SCHEMA,
        )


@pytest.mark.parametrize(
    "identifiers",
    [["module:A"], ["module:A", "module:A"]],
)
def test_each_review_finding_requires_its_own_blocker_identity(identifiers):
    """Incomplete or collapsed identities cannot hide a recurring second bug."""
    with pytest.raises(Stop, match="blocker IDs"):
        validate_response(
            {
                "approved": False,
                "reason": "Two independent defects remain.",
                "findings": ["Defect A", "Defect B"],
                "blocker_ids": identifiers,
            },
            REVIEW_SCHEMA,
        )


def test_review_calls_are_fresh_read_only_and_have_distinct_outputs(
    process_runner, tmp_path, monkeypatch
):
    """Each review uses a new invocation, never a resumed implementation chat."""
    calls = []

    def respond(command, cwd, *, input_text=None, check=True):
        assert cwd == tmp_path
        if "review" in command:
            assert input_text == "Inspect the complete task diff."
        else:
            assert "Inspect the complete task diff." in input_text
            assert "Independent review output:" in input_text
        assert check is True
        destination = Path(command[command.index("--output-last-message") + 1])
        destination.write_text(
            json.dumps(
                {
                    "approved": True,
                    "reason": "Checked",
                    "findings": [],
                    "blocker_ids": [],
                }
            )
        )
        calls.append(command)

    monkeypatch.setattr(process_runner, "run", respond)
    for _ in range(2):
        result = process_runner.codex(
            tmp_path,
            "Inspect the complete task diff.",
            review=True,
            formal=True,
        )
        assert result["approved"] is True
    for command in calls:
        assert command[:3] == ["codex", "exec", "--ephemeral"]
        assert command[command.index("--sandbox") + 1] == "read-only"
        if "review" in command:
            assert command[-2:] == ["review", "-"]
            assert "--output-schema" not in command
        else:
            assert command[-1] == "-"
            assert "--output-schema" in command
        assert "resume" not in command
        assert "--uncommitted" not in command
        assert "--base" not in command
    assert calls[0] != calls[1]
    assert len(calls) == 4
    assert calls[0] != calls[2]
    assert calls[1] != calls[3]


def test_formal_review_prose_is_assessed_without_losing_findings(
    process_runner, tmp_path, monkeypatch
):
    """Real CLI review prose requires a separate schema-supported assessment."""
    calls = []
    raw_review = (
        "Full review comments:\n"
        "- [P1] Prevent stale publication — scripts/ralph.py:10\n"
        "The old commit is pushed after newer changes are reviewed.\n"
    )

    def respond(command, _cwd, *, input_text=None, check=True):
        assert check is True
        destination = Path(command[command.index("--output-last-message") + 1])
        if "review" in command:
            destination.write_text(raw_review)
        else:
            assert raw_review in input_text
            destination.write_text(
                json.dumps(
                    {
                        "approved": False,
                        "reason": "The independent review found a defect.",
                        "findings": ["Stale publication"],
                        "blocker_ids": ["scripts/ralph.py:stale-publication"],
                    }
                )
            )
        calls.append(command)

    monkeypatch.setattr(process_runner, "run", respond)
    result = process_runner.codex(
        tmp_path, "Inspect all task changes.", review=True, formal=True
    )
    assert result["approved"] is False
    assert result["findings"] == ["Stale publication"]
    assert len(calls) == 2
    assert "--output-schema" not in calls[0]
    assert calls[0][-2:] == ["review", "-"]
    assert "review" not in calls[1]
    assert "--output-schema" in calls[1]
    assert all("--ephemeral" in command for command in calls)
    assert all("read-only" in command for command in calls)


@pytest.mark.parametrize(
    "raw_review,expected_error",
    [
        ("", "Empty independent review"),
        ("- [P1] A verified defect\nDetails of the defect.", "omitted"),
    ],
)
def test_incomplete_or_discarded_review_findings_cannot_pass(
    process_runner, tmp_path, monkeypatch, raw_review, expected_error
):
    """Empty reviews and assessments dropping recorded findings fail closed."""

    def respond(command, _cwd, **_kwargs):
        destination = Path(command[command.index("--output-last-message") + 1])
        if "review" in command:
            destination.write_text(raw_review)
        else:
            destination.write_text(
                json.dumps(
                    {
                        "approved": True,
                        "reason": "Claims nothing is wrong",
                        "findings": [],
                        "blocker_ids": [],
                    }
                )
            )

    monkeypatch.setattr(process_runner, "run", respond)
    with pytest.raises(Stop, match=expected_error):
        process_runner.codex(tmp_path, "Review task", review=True, formal=True)
