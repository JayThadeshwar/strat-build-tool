"""Interrupted gates must resume without reserving another implementation."""

import pytest
from test_ralph_integration import LocalProcesses, passing_quality, resume_queue
from test_ralph_integration import local_queue as local_queue

from scripts import ralph
from scripts.ralph_state import Stop


@pytest.mark.parametrize(
    "interruption", ["normal-review", "style-review", "quality"]
)
def test_pending_verification_resumes_without_another_implementation(
    local_queue, monkeypatch, interruption
):
    """Unchanged completed candidates retain their final implementation slot."""
    repository, _origin, state_root, state = local_queue
    task = state["tasks"][0]
    style = interruption == "style-review"
    task.update(normal_attempts=5 if style else 4, style_only=style)
    original_codex = LocalProcesses.codex
    implementations = []
    failures = []

    def codex(process, worktree, prompt, *, review=False, formal=False):
        if not review:
            implementations.append(True)
        if formal and interruption != "quality" and not failures:
            failures.append(True)
            raise Stop("Review authentication unavailable")
        return original_codex(
            process, worktree, prompt, review=review, formal=formal
        )

    def quality(runner, current, process, worktree):
        if interruption == "quality" and not failures:
            failures.append(True)
            raise Stop("Quality tool temporarily unavailable")
        return passing_quality(runner, current, process, worktree)

    monkeypatch.setattr(ralph, "Processes", LocalProcesses)
    monkeypatch.setattr(LocalProcesses, "codex", codex)
    monkeypatch.setattr(ralph.Runner, "quality", quality)
    with pytest.raises(Stop, match="unavailable"):
        ralph.Runner(repository, state_root, state).run()
    assert task["normal_attempts"] == 5
    assert task["style_attempts"] == int(style)
    resumed = resume_queue(repository, state_root)
    ralph.Runner(repository, state_root, resumed).run()
    restored = resumed["tasks"][0]
    assert restored["status"] == "published-awaiting-pr"
    assert restored["normal_attempts"] == 5
    assert restored["style_attempts"] == int(style)
    assert len(implementations) == 1
