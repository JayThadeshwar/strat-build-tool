"""Independent limits and durable approved queue regression checks."""

import json

import pytest

from scripts.ralph_state import (
    Stop,
    initialize,
    note_blocker,
    pause,
    remaining,
    reserve_attempt,
)


def test_normal_attempt_limit_is_not_reset_on_restart():
    """A persisted fifth normal attempt cannot gain a sixth on reload."""
    task = {"normal_attempts": 4, "style_attempts": 0, "style_only": False}
    assert reserve_attempt(task) == "normal"
    reloaded = json.loads(json.dumps(task))
    with pytest.raises(Stop, match="attempt"):
        reserve_attempt(reloaded)


def test_three_extra_attempts_only_for_black_and_pylint():
    """Style remediation has a separate bounded allowance."""
    task = {"normal_attempts": 5, "style_attempts": 0, "style_only": True}
    assert [reserve_attempt(task) for _ in range(3)] == ["style"] * 3
    with pytest.raises(Stop, match="attempt"):
        reserve_attempt(task)
    task["style_attempts"] = 0
    task["style_only"] = False
    with pytest.raises(Stop, match="attempt"):
        reserve_attempt(task)


def test_repeated_blocker_stops_entire_queue():
    """The same blocker twice halts every pending task."""
    state = {"status": "ready"}
    task = {"blockers": {}}
    assert note_blocker(state, task, "review:missing-data") is False
    assert note_blocker(state, task, "review:missing-data") is True
    assert state["status"] == "stopped"


def test_init_snapshots_content_and_rejects_missing_dependency(tmp_path):
    """Approved source edits cannot silently change a queued task."""
    task = tmp_path / "task.md"
    task.write_text("# Approved\n\nAcceptance: offline tests.\n")
    queue = tmp_path / "queue.json"
    queue.write_text(
        json.dumps(
            {
                "version": 1,
                "tasks": [
                    {
                        "id": "one",
                        "path": "task.md",
                        "branch": "test-one",
                        "depends_on": [],
                    }
                ],
            }
        )
    )
    state = initialize(queue, tmp_path / "state", tmp_path)
    task.write_text("unapproved edit")
    assert state["tasks"][0]["approved_markdown"].startswith("# Approved")
    data = json.loads(queue.read_text())
    data["tasks"][0]["depends_on"] = ["missing"]
    queue.write_text(json.dumps(data))
    with pytest.raises(Stop, match="depend"):
        initialize(queue, tmp_path / "other", tmp_path)


def test_different_blocker_breaks_consecutive_streak():
    """Historical recurrence alone does not trigger the two-attempt stop."""
    state = {"status": "ready"}
    task = {"blockers": {}}
    for code in ("A", "B", "A"):
        assert not note_blocker(state, task, code)
    assert state["status"] == "ready"
    assert note_blocker(state, task, "A")


def test_active_clock_charges_restart_downtime():
    """A process crash cannot silently restart a task's one-hour budget."""
    task = {"elapsed": 3500.0, "active_since": 1000.0}
    assert remaining(task, 1050.0) == 50.0
    with pytest.raises(Stop, match="time budget"):
        remaining(task, 1100.0)
    pause(task, 1050.0)
    assert task == {"elapsed": 3550.0, "active_since": None}
    assert remaining(task, 9000.0) == 50.0


def test_queue_cannot_inject_verified_or_publication_state(tmp_path):
    """Only controller-generated evidence may authorize publication."""
    queue = tmp_path / "queue.json"
    queue.write_text(
        json.dumps(
            {
                "version": 1,
                "tasks": [
                    {
                        "id": "one",
                        "path": "task.md",
                        "branch": "test-one",
                        "verified": True,
                    }
                ],
            }
        )
    )
    with pytest.raises(Stop, match="Unexpected queue"):
        initialize(queue, tmp_path / "state", tmp_path)
