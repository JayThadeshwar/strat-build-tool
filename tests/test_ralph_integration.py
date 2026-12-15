"""Exercise queue publication against real isolated local Git repositories.

Only model calls and quality checks are replaced: no network, credentials, or
external repository is used. Git, branches, worktrees, commits and pushes are
real so lifecycle assertions detect integration failures.
"""

import json
import subprocess
from pathlib import Path

import pytest

from scripts import ralph
from scripts.ralph_process import Processes
from scripts.ralph_state import Stop, initialize, new_task


def git_at(repository, *arguments):
    """Run fixture Git commands with failures exposed to the test."""
    return subprocess.check_output(
        ["git", "-C", str(repository), *arguments], text=True
    ).strip()


@pytest.fixture
def local_queue(tmp_path):
    """Create an approved task and local bare origin with one main commit."""
    origin = tmp_path / "origin.git"
    repository = tmp_path / "checkout"
    subprocess.run(
        ["git", "init", "--bare", "--initial-branch=main", str(origin)],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "clone", str(origin), str(repository)],
        check=True,
        capture_output=True,
    )
    git_at(repository, "config", "user.name", "Ralph Test")
    git_at(repository, "config", "user.email", "ralph@example.invalid")
    (repository / "sample.py").write_text('"""Fixture baseline."""\n')
    git_at(repository, "add", "sample.py")
    git_at(repository, "commit", "-m", "Fixture baseline")
    git_at(repository, "push", "--set-upstream", "origin", "main")
    (tmp_path / "task.md").write_text(
        "# Add result\n\n## Approved scope\nCreate result.txt.\n\n"
        "## Acceptance criteria\nContent is independently verified.\n\n"
        "## Constraints\nKeep the invoking checkout unchanged.\n"
    )
    queue = tmp_path / "queue.json"
    queue.write_text(
        json.dumps(
            {
                "version": 1,
                "tasks": [
                    {
                        "id": "result",
                        "path": "task.md",
                        "branch": "test-result",
                        "depends_on": [],
                    }
                ],
            }
        )
    )
    state_root = tmp_path / "state"
    state = initialize(queue, state_root, repository)
    return repository, origin, state_root, state


class LocalProcesses(Processes):
    """Keep Git real while replacing model calls with deterministic outcomes."""

    def codex(self, worktree, prompt, *, review=False, formal=False):
        """Write one task artifact or independently acknowledge its content."""
        if formal:
            assert review is True
        if review:
            assert (worktree / "result.txt").read_text() == "verified result\n"
            return {
                "approved": True,
                "reason": "Verified",
                "findings": [],
                "blocker_ids": [],
            }
        assert "Approved task" in prompt
        (worktree / "result.txt").write_text("verified result\n")
        return {
            "status": "done",
            "summary": "Added the requested result artifact.",
            "blocker": "",
            "tdd": "Fixture content verified independently.",
            "plan": "Small fixture task does not require a plan.",
            "utilities": "No utility functions were added.",
            "bugs": "No qualifying defects were found.",
            "proposal": None,
        }


def passing_quality(_runner, task, _process, worktree):
    """Replace tools while still requiring the observable task artifact."""
    assert (worktree / "result.txt").read_text() == "verified result\n"
    report = {
        "passed": True,
        "failed_checks": [],
        "checks": [{"id": "fixture-check", "passed": True}],
        "versions": {},
        "files": {"all": ["sample.py"], "runtime": ["sample.py"]},
    }
    task["quality"] = report
    return report


def test_real_worktree_commit_push_and_repeated_run_are_isolated(
    local_queue, monkeypatch
):
    """Successful completion publishes once without touching the main checkout."""
    repository, origin, state_root, state = local_queue
    baseline = git_at(repository, "rev-parse", "HEAD")
    monkeypatch.setattr(ralph, "Processes", LocalProcesses)
    monkeypatch.setattr(ralph.Runner, "quality", passing_quality)
    runner = ralph.Runner(repository, state_root, state)
    runner.run()
    task = state["tasks"][0]
    assert state["status"] == "complete"
    assert task["status"] == "published-awaiting-pr"
    assert task["normal_attempts"] == 1
    assert git_at(origin, "rev-parse", "test-result") == task["commit"]
    assert git_at(origin, "rev-list", "--count", "main..test-result") == "1"
    assert git_at(repository, "rev-parse", "HEAD") == baseline
    assert git_at(repository, "status", "--porcelain") == ""
    assert not (repository / "result.txt").exists()
    description = Path(task["pr_description"]).read_text()
    assert "## Change" in description
    assert "## Validation" in description
    assert "## Workflow" in description
    assert "## Bug tracking" in description
    runner.run()
    assert git_at(origin, "rev-list", "--count", "main..test-result") == "1"
    assert task["normal_attempts"] == 1


def test_repeated_quality_failure_never_commits_or_pushes(
    local_queue, monkeypatch
):
    """Two failing attempts stop the queue without publishing agent claims."""
    repository, origin, state_root, state = local_queue
    monkeypatch.setattr(ralph, "Processes", LocalProcesses)

    def failed_quality(_runner, task, _process, _worktree):
        report = {
            "passed": False,
            "failed_checks": ["pytest"],
            "checks": [
                {
                    "id": "pytest",
                    "passed": False,
                    "stdout": "FAILED tests/test_result.py::test_boundary - AssertionError",
                    "stderr": "",
                    "returncode": 1,
                }
            ],
        }
        task["quality"] = report
        return report

    monkeypatch.setattr(ralph.Runner, "quality", failed_quality)
    runner = ralph.Runner(repository, state_root, state)
    runner.run()
    task = state["tasks"][0]
    assert state["status"] == "stopped"
    assert task["normal_attempts"] == 2
    assert "commit" not in task
    assert git_at(Path(task["worktree"]), "rev-parse", "HEAD") == task["base"]
    assert git_at(origin, "branch", "--list", "test-result") == ""
    with pytest.raises(Stop, match="paused"):
        runner.run()
    assert task["normal_attempts"] == 2


def test_failed_review_never_publishes_even_with_passing_checks(
    local_queue, monkeypatch
):
    """Independent review findings block publication despite green tooling."""
    repository, origin, state_root, state = local_queue
    monkeypatch.setattr(ralph, "Processes", LocalProcesses)
    monkeypatch.setattr(ralph.Runner, "quality", passing_quality)
    monkeypatch.setattr(
        ralph.Runner,
        "review",
        lambda *_args: {
            "approved": False,
            "reason": "Missing boundary coverage",
            "findings": ["BOUNDARY-1: missing zero case"],
            "blocker_ids": ["result.txt:missing-zero-case"],
        },
    )
    ralph.Runner(repository, state_root, state).run()
    assert state["status"] == "stopped"
    assert state["tasks"][0]["normal_attempts"] == 2
    assert git_at(origin, "branch", "--list", "test-result") == ""


def interrupt_first_push(monkeypatch):
    """Simulate a transport outage after commit but before remote publication."""
    original = LocalProcesses.git
    attempts = []

    def push_failure(process, cwd, *arguments, check=True):
        if arguments and arguments[0] == "push":
            attempts.append(arguments)
            if len(attempts) == 1:
                raise Stop("Simulated push connection failure")
        return original(process, cwd, *arguments, check=check)

    monkeypatch.setattr(LocalProcesses, "git", push_failure)
    return attempts


def resume_queue(repository, state_root):
    """Use the public CLI to resolve a stopped task without resetting budgets."""
    assert (
        ralph.main(
            [
                "--repo",
                str(repository),
                "--state-dir",
                str(state_root),
                "resume",
                "--answer",
                "The fixture transport outage is resolved.",
            ]
        )
        == 0
    )
    return json.loads((state_root / "state.json").read_text())


def test_publication_retry_reuses_verified_commit_without_new_attempt(
    local_queue, monkeypatch
):
    """A push outage preserves one checked commit and the consumed budget."""
    repository, origin, state_root, state = local_queue
    monkeypatch.setattr(ralph, "Processes", LocalProcesses)
    monkeypatch.setattr(ralph.Runner, "quality", passing_quality)
    pushes = interrupt_first_push(monkeypatch)
    with pytest.raises(Stop, match="connection"):
        ralph.Runner(repository, state_root, state).run()
    commit = state["tasks"][0]["commit"]
    resumed = resume_queue(repository, state_root)
    ralph.Runner(repository, state_root, resumed).run()
    assert len(pushes) == 2
    assert resumed["tasks"][0]["commit"] == commit
    assert resumed["tasks"][0]["normal_attempts"] == 1
    assert git_at(origin, "rev-list", "--count", "main..test-result") == "1"


def test_changed_files_after_verified_commit_cannot_be_published(
    local_queue, monkeypatch
):
    """Saved gate success must never authorize a subsequently edited checkout."""
    repository, origin, state_root, state = local_queue
    monkeypatch.setattr(ralph, "Processes", LocalProcesses)
    monkeypatch.setattr(ralph.Runner, "quality", passing_quality)
    interrupt_first_push(monkeypatch)
    with pytest.raises(Stop, match="connection"):
        ralph.Runner(repository, state_root, state).run()
    worktree = Path(state["tasks"][0]["worktree"])
    (worktree / "result.txt").write_text("unreviewed edit\n")
    resumed = resume_queue(repository, state_root)
    with pytest.raises(Stop):
        ralph.Runner(repository, state_root, resumed).run()
    assert resumed["status"] == "stopped"
    assert git_at(origin, "branch", "--list", "test-result") == ""


def test_dependent_task_waits_for_merge_without_spending_an_attempt(
    local_queue, monkeypatch
):
    """A pushed prerequisite is insufficient to start dependent development."""
    repository, origin, state_root, state = local_queue
    state["tasks"].append(
        new_task(
            {
                "id": "dependent",
                "branch": "test-dependent",
                "depends_on": ["result"],
            },
            "# Dependent task\nRequires the result artifact on main.\n",
        )
    )
    monkeypatch.setattr(ralph, "Processes", LocalProcesses)
    monkeypatch.setattr(ralph.Runner, "quality", passing_quality)
    ralph.Runner(repository, state_root, state).run()
    assert state["status"] == "waiting"
    assert state["tasks"][0]["status"] == "published-awaiting-pr"
    assert state["tasks"][1]["normal_attempts"] == 0
    assert "base" not in state["tasks"][1]
    assert git_at(origin, "branch", "--list", "test-dependent") == ""
    assert not (state_root / "worktrees" / "dependent").exists()


def test_commit_hook_cannot_publish_unreviewed_changes(
    local_queue, monkeypatch
):
    """A hook changing the checked tree must stop publication after commit."""
    repository, origin, state_root, state = local_queue
    hook = repository / ".git" / "hooks" / "pre-commit"
    hook.write_text(
        "#!/bin/sh\n"
        "printf 'unreviewed hook change\\n' > result.txt\n"
        "git add result.txt\n"
    )
    hook.chmod(0o755)
    monkeypatch.setattr(ralph, "Processes", LocalProcesses)
    monkeypatch.setattr(ralph.Runner, "quality", passing_quality)
    with pytest.raises(Stop):
        ralph.Runner(repository, state_root, state).run()
    assert state["status"] == "stopped"
    assert git_at(origin, "branch", "--list", "test-result") == ""
