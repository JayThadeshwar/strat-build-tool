"""Protect the strict quality policy without invoking external tools."""

import json
import subprocess
import sys
from unittest.mock import MagicMock

import pytest

from scripts import quality
from scripts.quality import pylint_result, run_checks


def lint_report(score=9.7, error=0, fatal=0):
    """Build an independent minimal Pylint JSON2 response."""
    return json.dumps(
        {
            "messages": [],
            "statistics": {
                "score": score,
                "messageTypeCount": {"error": error, "fatal": fatal},
            },
        }
    )


@pytest.mark.parametrize("code", [0, 4, 8, 16, 28])
def test_strict_score_allows_warning_exit_bits(code):
    """A valid unrounded score above 9.5 permits warning-only exits."""
    result = pylint_result(lint_report(9.5000001), code)
    assert result["passed"] is True
    assert result["score"] == 9.5000001


@pytest.mark.parametrize(
    "output,code",
    [
        (lint_report(9.5), 0),
        (lint_report(float("nan")), 0),
        (lint_report(float("inf")), 0),
        (lint_report("10"), 0),
        (lint_report(True), 0),
        (lint_report(10, error=False), 0),
        (lint_report(10, fatal=-1), 0),
        (lint_report(10, error=1), 0),
        (lint_report(10, fatal=1), 0),
        (lint_report(10), 1),
        (lint_report(10), 2),
        (lint_report(10), 32),
        (lint_report(10), -9),
        (lint_report(10), 64),
        ("{}", 0),
        ("not json", 0),
    ],
)
def test_invalid_pylint_never_passes(output, code):
    """Bad scores, diagnostics, schemas, and invocation failures fail closed."""
    assert pylint_result(output, code)["passed"] is False


@pytest.fixture(name="command_runner")
def external_commands(monkeypatch, tmp_path):
    """Provide deterministic command responses and actual scope files."""
    for name in ["core.py", "tests/test_core.py", "scripts/new tool.py"]:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("", encoding="utf-8")
    calls = []
    responses = {}

    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        if "ls-files" in command and "*.py" not in command:
            output = ""
        elif "ls-files" in command:
            output = (
                "core.py\0tests/test_core.py\0scripts/new tool.py\0"
                "deleted.py\0core.py\0"
            )
        elif "--executable" in command:
            output = sys.executable
        elif "pylint" in command and "--version" not in command:
            output = lint_report()
        else:
            output = "version or command output"
        for token, response in responses.items():
            if token in command:
                if isinstance(response, Exception):
                    raise response
                return subprocess.CompletedProcess(command, *response)
        return subprocess.CompletedProcess(command, 0, output, "")

    monkeypatch.setattr(quality, "_execute", fake_run)
    return tmp_path, calls, responses


def test_complete_scope_options_and_order(command_runner):
    """Tracked/untracked filenames survive intact and both lint scopes agree."""
    repo, calls, _ = command_runner
    report = run_checks(repo)
    assert report["passed"] is True
    assert report["failed_checks"] == []
    assert report["files"] == {
        "all": ["core.py", "scripts/new tool.py", "tests/test_core.py"],
        "runtime": ["core.py", "scripts/new tool.py"],
    }
    stages = [check["id"] for check in report["checks"]]
    assert stages[-8:] == [
        "poetry",
        "ruff",
        "ruff-format",
        "pytest",
        "git-diff",
        "black",
        "pylint-runtime",
        "pylint-all",
    ]
    lint_calls = [
        command
        for command, _ in calls
        if "pylint" in command and "--version" not in command
    ]
    expected_options = [
        "--rcfile=/dev/null",
        "--max-line-length=80",
        "--py-version=3.9",
        "--persistent=n",
        "--reports=n",
        "--score=y",
        "--output-format=json2",
    ]
    assert lint_calls[0][3:10] == expected_options
    assert lint_calls[1][3:10] == expected_options
    assert ["poetry", "run", "pytest"] in [cmd for cmd, _ in calls]
    assert all(options["cwd"] == repo.resolve() for _, options in calls)
    assert all(0 < options["timeout"] <= 600 for _, options in calls)


@pytest.mark.parametrize("command", ["check", "pytest", "black"])
def test_failure_retains_logs_and_fails_report(command_runner, command):
    """Nonzero required commands cannot be mistaken for completion."""
    repo, _, responses = command_runner
    responses[command] = (1, "useful stdout", "useful stderr")
    report = run_checks(repo)
    assert report["passed"] is False
    failed = [check for check in report["checks"] if not check["passed"]]
    assert failed
    assert any(check["stderr"] == "useful stderr" for check in failed)


@pytest.mark.parametrize(
    "response",
    [(0, "", ""), FileNotFoundError("git missing")],
)
def test_empty_or_unavailable_scope_fails(command_runner, response):
    """Missing scope evidence blocks the gate before linting no files."""
    repo, _, responses = command_runner
    responses["ls-files"] = response
    report = run_checks(repo)
    assert report["passed"] is False
    assert "scope" in report["failed_checks"]


def test_timeout_is_failure_with_evidence(command_runner):
    """Timeouts preserve partial diagnostics and cannot satisfy a gate."""
    repo, _, responses = command_runner
    responses["pytest"] = subprocess.TimeoutExpired(
        ["pytest"], 2, output=b"partial output", stderr=b"partial error"
    )
    report = run_checks(repo)
    result = next(c for c in report["checks"] if c["id"] == "pytest")
    assert result["passed"] is False
    assert result["stdout"] == "partial output"
    assert "partial error" in result["stderr"]
    assert "pytest" in report["failed_checks"]


def test_inconsistent_message_counts_fail():
    """An error diagnostic cannot be hidden by inconsistent summary counts."""
    report = json.loads(lint_report(10))
    report["messages"] = [{"type": "error"}]
    assert pylint_result(json.dumps(report), 0)["passed"] is False


def test_deadline_stops_subsequent_commands(command_runner, monkeypatch):
    """A depleted total budget stops launch of any later subprocess."""
    repo, calls, _ = command_runner
    times = iter([0, 2])
    monkeypatch.setattr(quality.time, "monotonic", lambda: next(times, 2))
    report = run_checks(repo, timeout=1)
    assert report["passed"] is False
    assert calls == []
    assert "deadline exhausted" in report["checks"][0]["stderr"]


@pytest.mark.parametrize("budget", [0, -1, float("inf"), float("nan")])
def test_invalid_timeout_rejected_before_commands(command_runner, budget):
    """The total deadline cannot be disabled with invalid numeric values."""
    repo, calls, _ = command_runner
    with pytest.raises(ValueError, match="finite and positive"):
        run_checks(repo, timeout=budget)
    assert calls == []


def test_cli_preserves_full_json_outside_checkout(command_runner, capsys):
    """Console summaries remain small while the report retains all evidence."""
    repo, _, _ = command_runner
    destination = repo.parent / "quality-evidence.json"
    assert (
        quality.main(["--repo", str(repo), "--json-output", str(destination)])
        == 0
    )
    report = json.loads(destination.read_text(encoding="utf-8"))
    assert report["passed"] is True
    assert report["versions"]["pylint"] == "version or command output"
    summary = json.loads(capsys.readouterr().out)
    assert summary == {"passed": True, "failed_checks": []}


def test_temporary_tools_do_not_change_poetry_environment(command_runner):
    """Only Black and Pylint receive the isolated installation environment."""
    repo, calls, _ = command_runner
    tools_dir = repo.parent / "tools"
    assert run_checks(repo, tools_dir)["passed"] is True
    for command, options in calls:
        if "black" in command or "pylint" in command:
            assert options["env"]["PYTHONPATH"].split(quality.os.pathsep) == [
                str(tools_dir),
                str(repo),
            ]
        else:
            assert options["env"] is None


def test_target_poetry_interpreter_runs_optional_tools(command_runner):
    """Tool imports use the checked worktree's dependencies and Python."""
    repo, calls, responses = command_runner
    responses["--executable"] = (0, "/target/environment/python\n", "")
    assert run_checks(repo)["passed"] is True
    tool_calls = [cmd for cmd, _ in calls if "-m" in cmd]
    assert tool_calls
    assert all(cmd[0] == "/target/environment/python" for cmd in tool_calls)


def test_timeout_kills_process_group(monkeypatch, tmp_path):
    """A timed-out Poetry child and all its descendants are terminated."""
    process = MagicMock()
    process.pid = 1234
    process.__enter__.return_value = process
    process.communicate.side_effect = [
        subprocess.TimeoutExpired(["poetry"], 1),
        ("partial", "diagnostic"),
    ]
    launch = MagicMock(return_value=process)
    kill = MagicMock()
    monkeypatch.setattr(subprocess, "Popen", launch)
    monkeypatch.setattr(quality.os, "killpg", kill)
    with pytest.raises(subprocess.TimeoutExpired):
        quality._execute(["poetry"], cwd=tmp_path, env=None, timeout=1)
    assert launch.call_args.kwargs["start_new_session"] is True
    kill.assert_called_once_with(1234, quality.signal.SIGKILL)


def test_real_collection_error_is_repairable(tmp_path):
    """Pytest import errors are source failures despite sharing interrupt code."""
    (tmp_path / "test_broken.py").write_text(
        "import missing_quality_regression_dependency\n", encoding="utf-8"
    )
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "test_broken.py"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert result.returncode == 2
    assert "ERROR collecting test_broken.py" in result.stdout
    assert (
        quality.infrastructure_failure(
            {
                "id": "pytest",
                "passed": False,
                "returncode": result.returncode,
                "stdout": result.stdout,
                "stderr": result.stderr,
            }
        )
        is False
    )


@pytest.mark.parametrize(
    "code,output",
    [
        (2, "KeyboardInterrupt"),
        (2, ""),
        (3, "INTERNALERROR> unexpected failure"),
        (4, "ERROR: usage: pytest [options]"),
        (5, "no tests ran"),
        (2, "ERROR collecting test.py\nKeyboardInterrupt"),
    ],
)
def test_pytest_infrastructure_still_stops(code, output):
    """Interruptions, invalid invocations, and absent evidence stay blocked."""
    assert (
        quality.infrastructure_failure(
            {
                "id": "pytest",
                "passed": False,
                "returncode": code,
                "stdout": output,
                "stderr": "",
            }
        )
        is True
    )
