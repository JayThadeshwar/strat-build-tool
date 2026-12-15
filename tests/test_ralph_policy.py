"""Fail-closed scope authorization and controller report regressions."""

import json
import subprocess
from pathlib import Path
from unittest.mock import Mock

import pytest

from scripts.ralph import Runner, pr_description
from scripts.ralph_state import Stop, locked, new_task, reserve_attempt


@pytest.fixture(name="policy_runner")
def make_policy_runner(tmp_path):
    """Use a local queue without subprocesses for policy boundary tests."""
    task = new_task(
        {"id": "one", "branch": "test-one", "depends_on": []}, "# Approved task"
    )
    task.update(worktree=str(tmp_path), active_since=1.0)
    state = {"additions": 0, "tasks": [task], "status": "ready"}
    return Runner(tmp_path, tmp_path / "state", state), task


def test_scope_additions_share_one_three_change_budget(policy_runner):
    """Amendments and fresh tasks consume the same queue-wide allowance."""
    runner, task = policy_runner
    process = Mock()
    process.codex.return_value = {
        "approved": True,
        "reason": "Small direct support",
        "findings": [],
        "blocker_ids": [],
    }
    proposal = {
        "kind": "amend",
        "id": "",
        "branch": "",
        "markdown": "Document boundary",
        "reason": "Clarifies task",
        "acceptance": "Boundary documented",
    }
    runner.proposal(task, process, proposal)
    runner.proposal(
        task,
        process,
        {**proposal, "kind": "add", "id": "two", "branch": "docs-two"},
    )
    runner.proposal(task, process, proposal)
    assert runner.state["additions"] == 3
    assert len(task["amendments"]) == 2
    assert runner.state["tasks"][1]["normal_attempts"] == 0
    assert runner.state["tasks"][1]["depends_on"] == ["one"]
    with pytest.raises(Stop, match="three"):
        runner.proposal(task, process, proposal)
    assert process.codex.call_count == 3


def test_pr_description_includes_the_executed_validation_command():
    """Copied PR evidence must name the actual command, not just its label."""
    task = {
        "id": "task",
        "branch": "test-task",
        "base": "base-revision",
        "commit": "checked-revision",
        "quality": {
            "checks": [
                {
                    "id": "pytest",
                    "command": ["poetry", "run", "pytest"],
                    "passed": True,
                }
            ]
        },
        "implementation": {
            "summary": "Verified task behavior.",
            "tdd": "Observed red and green.",
            "plan": "Plan completed.",
            "utilities": "Existing helpers reused.",
            "bugs": "No qualifying defects found.",
        },
    }
    assert "`poetry run pytest`: passed" in pr_description(task)


def test_ambiguous_scope_assessment_is_recorded_but_not_permitted(
    policy_runner,
):
    """A reviewer finding overrides an inconsistent approved=true response."""
    runner, task = policy_runner
    process = Mock()
    process.codex.return_value = {
        "approved": True,
        "reason": "uncertain",
        "findings": ["API risk"],
        "blocker_ids": ["proposal:api-change"],
    }
    proposal = {
        "kind": "amend",
        "id": "",
        "branch": "",
        "markdown": "Change API",
        "reason": "Might help",
        "acceptance": "API changed",
    }
    with pytest.raises(Stop, match="user approval"):
        runner.proposal(task, process, proposal)
    assert runner.state["additions"] == 0
    assert task["amendments"] == []
    assert runner.state["proposals"][0]["assessment"]["findings"] == [
        "API risk"
    ]


def test_lock_rejects_concurrent_controller(tmp_path):
    """Two invocations cannot consume attempts or publish concurrently."""
    with locked(tmp_path):
        with pytest.raises(Stop, match="lock"):
            with locked(tmp_path):
                pytest.fail("Second lock unexpectedly acquired")
    with locked(tmp_path):
        assert (tmp_path / "runner.lock").exists()


def test_quality_report_requires_actual_complete_passing_checks(policy_runner):
    """An empty success object cannot stand in for required controller gates."""
    runner, task = policy_runner
    task["bootstrapped"] = True
    task["active_since"] = None
    process = Mock()

    def run(command, _worktree, **_kwargs):
        if "--json-output" in command:
            report_path = command[command.index("--json-output") + 1]
            Path(report_path).write_text(
                json.dumps(
                    {
                        "passed": True,
                        "failed_checks": [],
                        "checks": [],
                    }
                )
            )
        return subprocess.CompletedProcess(command, 0, "", "")

    process.run.side_effect = run
    with pytest.raises(Stop, match="required checks"):
        runner.quality(task, process, runner.repository)


def test_extra_style_attempt_rejects_behavior_change(policy_runner):
    """Additional attempts cannot extend implementation scope after
    five tries.
    """
    runner, task = policy_runner
    task.update(normal_attempts=5, style_only=True, base="base")
    runner.state["answers"] = []
    process = Mock()
    process.git.return_value = "base"
    process.codex.side_effect = [
        {"status": "done", "summary": "Changed behavior", "proposal": None},
        {
            "approved": False,
            "reason": "Behavior changed",
            "findings": ["scope"],
            "blocker_ids": ["proposal:scope"],
        },
    ]
    runner.guard = Mock()
    with pytest.raises(Stop, match="Style-only"):
        runner.attempt(task, process, runner.repository)
    assert task["normal_attempts"] == 5
    assert task["style_attempts"] == 1
    assert not task["verified"]
    assert process.codex.call_args.kwargs["review"] is True


def test_interrupted_style_attempt_retains_remaining_repair_allowance(
    policy_runner,
):
    """An auth failure cannot erase the last verified style-only diagnosis."""
    runner, task = policy_runner
    task.update(normal_attempts=5, style_only=True, base="base")
    runner.state["answers"] = []
    process = Mock()
    process.git.return_value = "base"
    process.codex.side_effect = Stop("authentication unavailable")
    with pytest.raises(Stop, match="authentication"):
        runner.attempt(task, process, runner.repository)
    persisted = json.loads(
        (runner.root / "state.json").read_text(encoding="utf-8")
    )
    restored = persisted["tasks"][0]
    assert restored["normal_attempts"] == 5
    assert restored["style_attempts"] == 1
    assert restored["style_only"] is True
    assert reserve_attempt(restored) == "style"
    assert restored["style_attempts"] == 2


def test_style_audit_includes_partial_changes_left_by_interrupted_attempt(
    policy_runner,
):
    """Later style audits retain the pre-repair tree across process restarts."""
    runner, task = policy_runner
    task.update(normal_attempts=5, style_only=True, base="base")
    runner.state["answers"] = []
    process = Mock()
    process.git.return_value = "original-style-tree"
    process.codex.side_effect = Stop("connection lost after partial edit")
    with pytest.raises(Stop, match="connection lost"):
        runner.attempt(task, process, runner.repository)
    persisted = json.loads(
        (runner.root / "state.json").read_text(encoding="utf-8")
    )
    restored = persisted["tasks"][0]
    assert restored["style_base"] == "original-style-tree"
    restarted = Runner(runner.repository, runner.root, persisted)
    restarted.guard = Mock()
    process.git.return_value = "partially-modified-tree"
    process.codex.side_effect = [
        {"status": "done", "summary": "Repaired", "proposal": None},
        {
            "approved": False,
            "reason": "Unrelated behavior change",
            "findings": ["scope"],
            "blocker_ids": ["module:scope"],
        },
    ]
    with pytest.raises(Stop, match="Style-only"):
        restarted.attempt(restored, process, runner.repository)
    assert "git diff original-style-tree" in process.codex.call_args.args[1]
    assert restored["style_attempts"] == 2
