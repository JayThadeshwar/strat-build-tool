"""Keep clarification handoffs local to their independently approved task."""

import json
from pathlib import Path

import pytest

from scripts.ralph import Runner, task_prompt
from scripts.ralph_process import Processes
from scripts.ralph_state import new_task


def test_fresh_task_receives_only_its_own_clarifications():
    """A prior task's answer cannot silently expand the next task's context."""
    task = new_task(
        {"id": "current", "branch": "test-current", "depends_on": []},
        "# Current task\nVerify current behavior.",
    )
    prompt = task_prompt(
        task,
        [
            {"task_id": "previous", "answer": "UNRELATED_PREVIOUS_CONTEXT"},
            {"task_id": "current", "answer": "RELEVANT_CURRENT_CLARIFICATION"},
            {"answer": "UNTAGGED_CONTEXT"},
        ],
        "normal",
    )
    assert "RELEVANT_CURRENT_CLARIFICATION" in prompt
    assert "UNRELATED_PREVIOUS_CONTEXT" not in prompt
    assert "UNTAGGED_CONTEXT" not in prompt


@pytest.fixture
def clarified_review(tmp_path):
    """Provide an approved task whose export format was explicitly clarified."""
    task = new_task(
        {"id": "current", "branch": "test-current", "depends_on": []},
        "# Export task\nExport results as JSON.",
    )
    task.update(base="base-commit", quality={"checks": [], "failed_checks": []})
    state = {
        "answers": [
            {"task_id": "previous", "answer": "UNRELATED_PREVIOUS_CONTEXT"},
            {
                "task_id": "current",
                "answer": "Export CSV instead of JSON; this replaces the task format.",
            },
            {"answer": "UNTAGGED_CONTEXT"},
        ]
    }
    return (
        Runner(tmp_path, tmp_path / "state", state),
        Processes(tmp_path / "state", task),
        task,
    )


def test_review_receives_current_clarification(
    clarified_review, tmp_path, monkeypatch
):
    """Review must judge the clarified CSV requirement, not stale JSON scope."""
    runner, process, task = clarified_review
    prompts = []

    def capture(_worktree, prompt, *, review=False, formal=False):
        assert review is True
        assert formal is True
        prompts.append(prompt)
        return {"approved": True}

    monkeypatch.setattr(process, "codex", capture)
    runner.review(task, process, tmp_path)
    assert len(prompts) == 1
    assert "Export CSV instead of JSON" in prompts[0]
    assert "UNRELATED_PREVIOUS_CONTEXT" not in prompts[0]
    assert "UNTAGGED_CONTEXT" not in prompts[0]


def test_formal_review_and_assessment_preserve_current_clarification(
    clarified_review, tmp_path, monkeypatch
):
    """Both fresh review processes retain the same task-scoped clarification."""
    runner, process, task = clarified_review
    prompts = []

    def respond(command, _cwd, *, input_text=None, check=True):
        assert check is True
        prompts.append(input_text)
        destination = Path(command[command.index("--output-last-message") + 1])
        if "review" in command:
            destination.write_text("Completed review: no actionable findings.")
        else:
            destination.write_text(
                json.dumps(
                    {
                        "approved": True,
                        "reason": "The clarified task is satisfied.",
                        "findings": [],
                        "blocker_ids": [],
                    }
                )
            )

    monkeypatch.setattr(process, "run", respond)
    assert runner.review(task, process, tmp_path)["approved"] is True
    assert len(prompts) == 2
    for prompt in prompts:
        assert "Export CSV instead of JSON" in prompt
        assert "UNRELATED_PREVIOUS_CONTEXT" not in prompt
        assert "UNTAGGED_CONTEXT" not in prompt
