"""Protect publication retries against stale commits and interrupted repairs."""

from pathlib import Path

import pytest
from test_ralph_integration import (
    LocalProcesses,
    git_at,
    interrupt_first_push,
    passing_quality,
    resume_queue,
)
from test_ralph_integration import local_queue as local_queue

from scripts import ralph
from scripts.ralph_state import Stop


@pytest.fixture(name="edited_publication")
def failed_push_with_reviewed_edits(local_queue, monkeypatch):
    """Stop once on transport failure and again to invalidate changed files."""
    repository, origin, state_root, state = local_queue
    monkeypatch.setattr(ralph, "Processes", LocalProcesses)
    monkeypatch.setattr(ralph.Runner, "quality", passing_quality)
    interrupt_first_push(monkeypatch)
    with pytest.raises(Stop, match="connection"):
        ralph.Runner(repository, state_root, state).run()
    task = state["tasks"][0]
    old_commit = task["commit"]
    worktree = Path(task["worktree"])
    (worktree / "correction.txt").write_text("independently verified repair\n")
    resumed = resume_queue(repository, state_root)
    with pytest.raises(Stop, match="changed after verification"):
        ralph.Runner(repository, state_root, resumed).run()
    assert resumed["tasks"][0]["verified"] is False
    original_review = LocalProcesses.codex

    def review_repair(process, checkout, prompt, *, review=False, formal=False):
        result = original_review(
            process, checkout, prompt, review=review, formal=formal
        )
        if review:
            assert (checkout / "correction.txt").read_text() == (
                "independently verified repair\n"
            )
        return result

    monkeypatch.setattr(LocalProcesses, "codex", review_repair)
    resumed = resume_queue(repository, state_root)
    return repository, origin, state_root, resumed, worktree, old_commit


def test_reverified_changes_create_followup_commit(edited_publication):
    """A reviewed repair after a failed push is committed and published."""
    repository, origin, state_root, state, worktree, old = edited_publication
    runner = ralph.Runner(repository, state_root, state)
    runner.run()
    task = state["tasks"][0]
    assert task["commit"] != old
    assert git_at(origin, "show", "test-result:correction.txt") == (
        "independently verified repair"
    )
    assert git_at(origin, "rev-parse", "test-result^{tree}") == git_at(
        worktree, "write-tree"
    )
    assert git_at(worktree, "status", "--porcelain") == ""
    assert git_at(origin, "rev-list", "--count", "main..test-result") == "2"
    assert task["normal_attempts"] == 2
    runner.run()
    assert git_at(origin, "rev-list", "--count", "main..test-result") == "2"


@pytest.mark.parametrize("after_commit", [False, True])
def test_interrupted_followup_commit_recovers_reserved_parent(
    edited_publication, monkeypatch, after_commit
):
    """Recovery recognizes a repair commit parented by the earlier commit."""
    repository, origin, state_root, state, worktree, old = edited_publication
    original_git = LocalProcesses.git
    interrupted = []

    def fail_after_commit(process, checkout, *arguments, check=True):
        if arguments[0] == "commit" and not interrupted:
            interrupted.append(True)
            if after_commit:
                original_git(process, checkout, *arguments, check=check)
            raise Stop("Interrupted during repair commit")
        return original_git(process, checkout, *arguments, check=check)

    monkeypatch.setattr(LocalProcesses, "git", fail_after_commit)
    with pytest.raises(Stop, match="during repair commit"):
        ralph.Runner(repository, state_root, state).run()
    task = state["tasks"][0]
    assert task["commit"] == old
    assert task["publication_parent"] == old
    repaired = git_at(worktree, "rev-parse", "HEAD")
    assert (repaired != old) is after_commit
    resumed = resume_queue(repository, state_root)
    ralph.Runner(repository, state_root, resumed).run()
    published = resumed["tasks"][0]["commit"]
    if after_commit:
        assert published == repaired
    assert published != old
    assert git_at(origin, "rev-parse", "test-result") == published
    assert git_at(origin, "rev-list", "--count", "main..test-result") == "2"
    assert git_at(worktree, "status", "--porcelain") == ""
    assert resumed["tasks"][0]["normal_attempts"] == 2


def test_interrupted_initial_commit_recovers_base_parent(
    local_queue, monkeypatch
):
    """Initial publication still recovers its commit relative to the base."""
    repository, origin, state_root, state = local_queue
    monkeypatch.setattr(ralph, "Processes", LocalProcesses)
    monkeypatch.setattr(ralph.Runner, "quality", passing_quality)
    original_git = LocalProcesses.git
    interrupted = []

    def fail_after_commit(process, checkout, *arguments, check=True):
        result = original_git(process, checkout, *arguments, check=check)
        if arguments[0] == "commit" and not interrupted:
            interrupted.append(True)
            raise Stop("Interrupted after initial commit")
        return result

    monkeypatch.setattr(LocalProcesses, "git", fail_after_commit)
    with pytest.raises(Stop, match="after initial commit"):
        ralph.Runner(repository, state_root, state).run()
    task = state["tasks"][0]
    assert "commit" not in task
    worktree = Path(task["worktree"])
    created = git_at(worktree, "rev-parse", "HEAD")
    assert created != task["base"]
    resumed = resume_queue(repository, state_root)
    ralph.Runner(repository, state_root, resumed).run()
    assert resumed["tasks"][0]["commit"] == created
    assert resumed["tasks"][0]["normal_attempts"] == 1
    assert git_at(origin, "rev-parse", "test-result") == created
    assert git_at(origin, "rev-list", "--count", "main..test-result") == "1"


def test_branch_switching_commit_hook_never_claims_publication(
    local_queue, monkeypatch
):
    """A hook cannot publish the old branch while recording another commit."""
    repository, origin, state_root, state = local_queue
    hook = repository / ".git" / "hooks" / "pre-commit"
    hook.write_text("#!/bin/sh\ngit switch -c scratch\n")
    hook.chmod(0o755)
    monkeypatch.setattr(ralph, "Processes", LocalProcesses)
    monkeypatch.setattr(ralph.Runner, "quality", passing_quality)
    with pytest.raises(Stop, match="branch"):
        ralph.Runner(repository, state_root, state).run()
    task = state["tasks"][0]
    assert task["status"] != "published-awaiting-pr"
    assert state["status"] == "stopped"
    assert git_at(origin, "branch", "--list", "test-result") == ""
    assert (
        git_at(Path(task["worktree"]), "branch", "--show-current") == "scratch"
    )


@pytest.mark.parametrize("failure", ["write", "replace"])
def test_report_failure_after_push_can_resume_without_republishing(
    local_queue, monkeypatch, failure
):
    """Report failures leave a resumable task with one commit and one push."""
    repository, origin, state_root, state = local_queue
    monkeypatch.setattr(ralph, "Processes", LocalProcesses)
    monkeypatch.setattr(ralph.Runner, "quality", passing_quality)
    original_git = LocalProcesses.git
    pushes = []

    def record_push(process, checkout, *arguments, check=True):
        if arguments[0] == "push":
            pushes.append(arguments)
        return original_git(process, checkout, *arguments, check=check)

    monkeypatch.setattr(LocalProcesses, "git", record_push)
    operation = "open" if failure == "write" else "replace"
    original_operation = getattr(Path, operation)
    injected = []

    def failed_report(path, *arguments, **kwargs):
        if "-PR." in path.name and not injected:
            injected.append(True)
            raise OSError("Simulated report failure")
        return original_operation(path, *arguments, **kwargs)

    monkeypatch.setattr(Path, operation, failed_report)
    with pytest.raises(Stop, match="report failure"):
        ralph.Runner(repository, state_root, state).run()
    task = state["tasks"][0]
    commit = task["commit"]
    assert git_at(origin, "rev-parse", "test-result") == commit
    assert task["status"] != "published-awaiting-pr"
    assert not (state_root / "reports" / "result-PR.md").exists()
    resumed = resume_queue(repository, state_root)
    ralph.Runner(repository, state_root, resumed).run()
    completed = resumed["tasks"][0]
    assert completed["status"] == "published-awaiting-pr"
    assert completed["commit"] == commit
    assert completed["normal_attempts"] == 1
    assert Path(completed["pr_description"]).read_text().startswith("## Change")
    assert len(pushes) == 1
    assert git_at(origin, "rev-list", "--count", "main..test-result") == "1"


def test_remote_ref_must_match_reviewed_commit(local_queue, monkeypatch):
    """An apparent push success cannot hide a remote ref at the wrong commit."""
    repository, origin, state_root, state = local_queue
    monkeypatch.setattr(ralph, "Processes", LocalProcesses)
    monkeypatch.setattr(ralph.Runner, "quality", passing_quality)
    original_git = LocalProcesses.git

    def move_remote_after_push(process, checkout, *arguments, check=True):
        result = original_git(process, checkout, *arguments, check=check)
        if arguments[0] == "push":
            git_at(origin, "update-ref", "refs/heads/test-result", "main")
        return result

    monkeypatch.setattr(LocalProcesses, "git", move_remote_after_push)
    with pytest.raises(Stop, match="remote"):
        ralph.Runner(repository, state_root, state).run()
    assert state["tasks"][0]["status"] != "published-awaiting-pr"
    assert state["status"] == "stopped"
