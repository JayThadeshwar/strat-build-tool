"""Real signal handling must stop workers before releasing the queue lock."""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from scripts.ralph import Runner
from scripts.ralph_state import Stop, initialize


def launch_controller(tmp_path):
    """Start the real CLI with a sleeping local worker instead of Git/Codex."""
    task_path = tmp_path / "task.md"
    task_path.write_text("# Approved task", encoding="utf-8")
    queue = tmp_path / "queue.json"
    queue.write_text(
        json.dumps(
            {
                "version": 1,
                "tasks": [
                    {
                        "id": "signal",
                        "path": "task.md",
                        "branch": "test-signal",
                        "depends_on": [],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    state_root = tmp_path / "state"
    initialize(queue, state_root, tmp_path)
    marker = tmp_path / "worker.pid"
    harness = tmp_path / "controller.py"
    harness.write_text(
        """import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from scripts import ralph
ralph.shutil.which = lambda name: name
def prepare(self, task, process):
    process.run([sys.executable, "-c",
        "import os, pathlib, sys, time; "
        "pathlib.Path(sys.argv[1]).write_text(str(os.getpid())); time.sleep(60)",
        sys.argv[4]], self.repository)
    return None
ralph.Runner.prepare = prepare
raise SystemExit(ralph.main(["--repo", sys.argv[2], "--state-dir", sys.argv[3], "run"]))
""",
        encoding="utf-8",
    )
    process = subprocess.Popen(
        [
            sys.executable,
            str(harness),
            str(Path(__file__).resolve().parents[1]),
            str(tmp_path),
            str(state_root),
            str(marker),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    deadline = time.monotonic() + 5
    while not marker.exists() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert marker.exists(), "Local worker did not start"
    return process, int(marker.read_text(encoding="utf-8")), state_root


def alive(pid):
    """Inspect only the known test worker process."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def cleanup(controller, worker):
    """Reap the controlled harness even when its regression assertion fails."""
    for pid in (worker, controller.pid):
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    controller.communicate(timeout=5)


def test_sigterm_cleans_worker_and_requires_explicit_resume(tmp_path):
    """Catchable controller termination kills the worker and persists a stop."""
    controller, worker, state_root = launch_controller(tmp_path)
    try:
        controller.send_signal(signal.SIGTERM)
        controller.wait(timeout=5)
        assert not alive(worker), "SIGTERM left the task worker alive"
        state = json.loads(
            (state_root / "state.json").read_text(encoding="utf-8")
        )
        assert state["status"] == "stopped"
        assert state["tasks"][0]["active_since"] is None
        with pytest.raises(Stop, match="resume"):
            Runner(tmp_path, state_root, state).run()
    finally:
        cleanup(controller, worker)


def test_sigkill_restart_stops_before_launching_another_worker(
    tmp_path, monkeypatch
):
    """Uncatchable termination leaves durable evidence blocking auto-restart."""
    controller, worker, state_root = launch_controller(tmp_path)
    try:
        controller.send_signal(signal.SIGKILL)
        controller.wait(timeout=5)
        state = json.loads(
            (state_root / "state.json").read_text(encoding="utf-8")
        )
        runner = Runner(tmp_path, state_root, state)
        launched = []
        monkeypatch.setattr(
            runner, "run_task", lambda task: launched.append(task)
        )
        with pytest.raises(Stop, match="resume"):
            runner.run()
        assert not launched
        assert state["status"] == "stopped"
    finally:
        cleanup(controller, worker)
