"""Durable task queue state and bounded retry policy."""

import fcntl
import hashlib
import json
import os
import re
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

STYLE_CHECKS = {"black", "pylint-runtime", "pylint-all"}
BRANCH = re.compile(
    r"(?:feat|fix|patch|docs|test|refactor|chore)-[a-z0-9]+(?:-[a-z0-9]+)*"
)
IDENTIFIER = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


class Stop(RuntimeError):
    """A fail-closed condition requiring explicit user intervention."""


def digest(content: str) -> str:
    """Return the immutable approved-content fingerprint."""
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def atomic_json(path: Path, value: dict) -> None:
    """Serialize state with deterministic formatting and atomic replacement."""
    atomic_text(path, json.dumps(value, indent=2, sort_keys=True) + "\n")


def atomic_text(path: Path, value: str) -> None:
    """Replace text atomically after flushing its temporary file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        stream.write(value)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


@contextmanager
def locked(root: Path) -> Iterator[None]:
    """Hold a nonblocking OS lock, automatically released after a crash."""
    root.mkdir(parents=True, exist_ok=True)
    with (root / "runner.lock").open("a", encoding="utf-8") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise Stop("Another runner holds this queue lock") from error
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def new_task(specification: dict, markdown: str) -> dict:
    """Validate task identity and create initial accounting fields."""
    if not IDENTIFIER.fullmatch(specification.get("id", "")):
        raise Stop("Invalid task id")
    if not BRANCH.fullmatch(specification.get("branch", "")):
        raise Stop("Branch must use type-kebab-case")
    if not markdown.strip():
        raise Stop("Approved task Markdown is empty")
    return {
        **specification,
        "approved_markdown": markdown,
        "approved_sha256": digest(markdown),
        "amendments": [],
        "status": "pending",
        "normal_attempts": 0,
        "style_attempts": 0,
        "style_only": False,
        "elapsed": 0.0,
        "active_since": None,
        "blockers": {},
        "feedback": "",
    }


def initialize(queue: Path, root: Path, repository: Path) -> dict:
    """Snapshot an explicitly approved queue without replacing
    existing state.
    """
    if (root / "state.json").exists():
        raise Stop("Queue already initialized; budgets cannot be reset")
    source = json.loads(queue.read_text(encoding="utf-8"))
    if source.get("version") != 1 or not source.get("tasks"):
        raise Stop("Expected nonempty version 1 queue")
    tasks = []
    seen = set()
    branches = set()
    for specification in source["tasks"]:
        if set(specification) - {"id", "path", "branch", "depends_on"}:
            raise Stop("Unexpected queue task fields")
        dependencies = specification.get("depends_on", [])
        if not isinstance(dependencies, list) or any(
            item not in seen for item in dependencies
        ):
            raise Stop("Task dependencies must reference earlier queue tasks")
        markdown = (queue.parent / specification["path"]).read_text(
            encoding="utf-8"
        )
        task = new_task({**specification, "depends_on": dependencies}, markdown)
        if task["id"] in seen or task["branch"] in branches:
            raise Stop("Duplicate task id or branch")
        tasks.append(task)
        seen.add(task["id"])
        branches.add(task["branch"])
    state = {
        "version": 1,
        "repository": str(repository.resolve()),
        "created_at": time.time(),
        "status": "ready",
        "additions": 0,
        "answers": [],
        "tasks": tasks,
    }
    atomic_json(root / "state.json", state)
    return state


def reserve_attempt(task: dict) -> str:
    """Persist this reservation before launching an implementation process."""
    if task["normal_attempts"] < 5:
        task["normal_attempts"] += 1
        return "normal"
    if task["style_only"] and task["style_attempts"] < 3:
        task["style_attempts"] += 1
        return "style"
    raise Stop("Implementation attempt budget exhausted")


def note_blocker(state: dict, task: dict, code: str) -> bool:
    """Record one issue using the same consecutive-attempt policy."""
    return note_blockers(state, task, [code])


def remaining(task: dict, now: float) -> float:
    """Charge all active wall time, including an interrupted
    process's downtime.
    """
    active = task["active_since"]
    spent = task["elapsed"] + (max(0.0, now - active) if active else 0.0)
    if spent >= 3600:
        raise Stop("Task time budget exhausted (3600 seconds)")
    return 3600 - spent


def pause(task: dict, now: float) -> None:
    """Stop the active clock while preserving all previously consumed time."""
    if task["active_since"] is not None:
        task["elapsed"] += max(0.0, now - task["active_since"])
        task["active_since"] = None


def _normalized_diagnostic(text: str, worktree: Path) -> str:
    """Remove terminal styling and worktree prefixes from diagnostic text."""
    text = re.sub(r"\x1b\[[0-9;]*m", "", text).replace(str(worktree) + "/", "")
    return re.sub(r"\bin \d+(?:\.\d+)?s\b", "in <duration>", text).strip()


def _check_issues(check: dict, worktree: Path) -> list[str]:
    """Extract individual diagnostics without volatile summaries or counters."""
    output = _normalized_diagnostic(check.get("stdout", ""), worktree)
    error = _normalized_diagnostic(check.get("stderr", ""), worktree)
    identifier = check["id"]
    if identifier.startswith("pylint-"):
        try:
            messages = json.loads(check["stdout"])["messages"]
            issues = [
                json.dumps([item["path"], item["symbol"], item["message"]])
                for item in messages
            ]
            if issues:
                return [
                    _normalized_diagnostic(item, worktree) for item in issues
                ]
        except (ValueError, KeyError, TypeError):
            pass  # Malformed diagnostics retain full output in the fallback.
    if identifier == "pytest":
        issues = [
            line
            for line in output.splitlines()
            if line.startswith(("FAILED ", "ERROR "))
        ]
        if issues:
            return issues
    if identifier == "black":
        issues = [
            line
            for line in (output + "\n" + error).splitlines()
            if line.startswith("would reformat ")
        ]
        if issues:
            return issues
    return [json.dumps([check.get("returncode"), output, error])]


def quality_blockers(report: dict, worktree: Path) -> list[str]:
    """Fingerprint actual failing issues rather than entire check names."""
    keys = set()
    for check in report["checks"]:
        if not check["passed"]:
            prefix = (
                "pylint" if check["id"].startswith("pylint-") else check["id"]
            )
            keys.update(
                "quality:" + prefix + ":" + digest(issue)
                for issue in _check_issues(check, worktree)
            )
    return sorted(keys)


def note_blockers(state: dict, task: dict, codes: list[str]) -> bool:
    """Stop if any issue also blocked the immediately preceding attempt."""
    current = set(codes)
    previous = set(task.get("last_blockers", [task.get("last_blocker")]))
    for code in current:
        task["blockers"][code] = task["blockers"].get(code, 0) + 1
    repeated = current & previous
    task["last_blockers"] = sorted(current)
    if repeated:
        state["status"] = "stopped"
        state["reason"] = "Repeated blocker: " + ", ".join(sorted(repeated))
    return bool(repeated)
