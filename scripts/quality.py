"""Run the repository's fixed quality policy and retain structured evidence."""

import argparse
import json
import math
import os
import re
import signal
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

PYLINT_OPTIONS = [
    "--rcfile=/dev/null",
    "--max-line-length=80",
    "--py-version=3.9",
    "--persistent=n",
    "--reports=n",
    "--score=y",
    "--output-format=json2",
]


def infrastructure_failure(check: dict[str, Any]) -> bool:
    """Distinguish unavailable gate evidence from repairable source findings."""
    if check["passed"]:
        return False
    code = check.get("returncode")
    identifier = check["id"]
    if (
        check.get("error")
        or not isinstance(code, int)
        or isinstance(code, bool)
        or code < 0
        or identifier.startswith("version-")
        or identifier in {"scope", "interpreter"}
    ):
        return True
    if identifier.startswith("pylint-"):
        return bool(code & 33) or code > 63
    if identifier == "git-diff":
        return code not in (0, 1, 2) and not (
            code == 3 and "--no-index" in check.get("command", [])
        )
    if identifier == "pytest" and code == 2:
        output = check.get("stdout", "") + check.get("stderr", "")
        return not (
            "ERROR collecting " in output
            and re.search(r"Interrupted: \d+ errors? during collection", output)
            and "KeyboardInterrupt" not in output
            and "INTERNALERROR>" not in output
        )
    return code not in (0, 1)


def pylint_result(output: str, returncode: int) -> dict[str, Any]:
    """Validate JSON2 output, preserving the unrounded score as evidence.

    Args:
        output: Raw Pylint standard output.
        returncode: Actual subprocess exit status.

    Returns:
        Passing status, score when available, and any schema failure.
    """
    try:
        report = json.loads(output)
        stats = report["statistics"]
        score = stats["score"]
        counts = stats["messageTypeCount"]
        messages = report["messages"]
        valid_score = (
            isinstance(score, (int, float))
            and not isinstance(score, bool)
            and math.isfinite(score)
            and score <= 10
        )
        valid_counts = all(
            isinstance(counts[key], int)
            and not isinstance(counts[key], bool)
            and counts[key] >= 0
            for key in ("error", "fatal")
        )
        if (
            not valid_score
            or not valid_counts
            or not isinstance(messages, list)
        ):
            raise ValueError("Invalid Pylint score, counts, or messages")
        diagnostic_failure = any(
            message["type"] in ("error", "fatal") for message in messages
        )
        return {
            "score": score,
            "passed": (
                0 <= returncode <= 63
                and not returncode & 35
                and score > 9.5
                and counts["error"] == counts["fatal"] == 0
                and not diagnostic_failure
            ),
        }
    except (ValueError, KeyError, TypeError) as exc:
        return {"passed": False, "error": f"Invalid Pylint JSON: {exc}"}


def _text(value: Any) -> str:
    """Normalize partial subprocess output, including timeout byte streams."""
    return (
        value.decode("utf-8", errors="replace")
        if isinstance(value, bytes)
        else str(value or "")
    )


def _execute(
    command: list[str],
    *,
    cwd: Path,
    env: Optional[dict[str, str]],
    timeout: float,
) -> subprocess.CompletedProcess:
    """Terminate the command group on timeout or controller interruption."""
    with subprocess.Popen(
        command,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    ) as process:
        try:
            stdout, stderr = process.communicate(timeout=timeout)
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.communicate()
            raise
    return subprocess.CompletedProcess(
        command, process.returncode, stdout, stderr
    )


@dataclass
class _Commands:
    """Execute checks against one repository within a shared deadline."""

    repo: Path
    deadline: float
    tools_env: dict[str, str]

    def run(
        self, identifier: str, command: list[str], *, tool: bool = False
    ) -> dict[str, Any]:
        """Return complete diagnostics even when a command fails to launch."""
        result = {
            "id": identifier,
            "command": command,
            "passed": False,
            "returncode": None,
            "stdout": "",
            "stderr": "",
        }
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            result["stderr"] = "Total quality deadline exhausted"
            return result
        try:
            completed = _execute(
                command,
                cwd=self.repo,
                env=self.tools_env if tool else None,
                timeout=remaining,
            )
            result.update(
                returncode=completed.returncode,
                stdout=completed.stdout,
                stderr=completed.stderr,
                passed=completed.returncode == 0,
            )
        except subprocess.TimeoutExpired as exc:
            result.update(
                stdout=_text(exc.stdout),
                stderr=f"{_text(exc.stderr)}\nCommand timed out",
            )
        except OSError as exc:
            result["stderr"] = str(exc)
        return result


def _scope(repo: Path, result: dict[str, Any]) -> dict[str, list[str]]:
    """Resolve Git's tracked and nonignored untracked Python file inventory."""
    if not result["passed"]:
        return {"all": [], "runtime": []}
    paths = sorted(set(filter(None, result["stdout"].split("\0"))))
    if any(
        Path(path).is_absolute() or ".." in Path(path).parts for path in paths
    ):
        result.update(passed=False, stderr="Invalid repository scope paths")
        paths = []
    files = [path for path in paths if (repo / path).is_file()]
    runtime = [path for path in files if not path.startswith("tests/")]
    if not files or not runtime:
        result.update(passed=False, stderr="Empty Python quality scope")
    return {"all": files, "runtime": runtime}


def _tool_environment(repo: Path, tools_dir: Optional[Path]) -> dict[str, str]:
    """Expose tools and project dependencies without changing Poetry."""
    env = os.environ.copy()
    if tools_dir is not None:
        tools_dir = tools_dir.resolve()
        env["PYTHONPATH"] = os.pathsep.join([str(tools_dir), str(repo)])
        env["BLACK_CACHE_DIR"] = str(tools_dir / "black-cache")
        env["PYLINTHOME"] = str(tools_dir / "pylint-cache")
    return env


def _whitespace_check(runner: _Commands) -> dict[str, Any]:
    """Check tracked changes and untracked files without touching the index."""
    tracked = runner.run("git-diff", ["git", "diff", "--check", "HEAD"])
    inventory = runner.run(
        "scope",
        ["git", "ls-files", "--others", "--exclude-standard", "-z"],
    )
    checks = [tracked, inventory]
    if inventory["passed"]:
        for path in filter(None, inventory["stdout"].split("\0")):
            result = runner.run(
                "git-diff",
                [
                    "git",
                    "diff",
                    "--no-index",
                    "--check",
                    "--",
                    "/dev/null",
                    path,
                ],
            )
            # --no-index implies --exit-code: bit 1 means different content.
            result["passed"] = result["returncode"] in (0, 1)
            if result["returncode"] == 1 and result["stderr"]:
                result.update(
                    passed=False, error="Untracked whitespace check failed"
                )
            checks.append(result)
    failures = [check for check in checks if not check["passed"]]
    unavailable = [check for check in failures if infrastructure_failure(check)]
    result = dict((unavailable or failures or checks)[0])
    result.update(id="git-diff", checks=checks)
    for stream in ("stdout", "stderr"):
        result[stream] = "\n".join(
            check[stream]
            for check in checks
            if check is not inventory or not check["passed"]
        )
    if unavailable:
        result["error"] = "Whitespace evidence unavailable"
    return result


def run_checks(
    repo: Path, tools_dir: Optional[Path] = None, timeout: float = 600.0
) -> dict[str, Any]:
    """Run fixed policy checks; no target repository helper is imported.

    Args:
        repo: Target checkout containing the files and project dependencies.
        tools_dir: Optional externally provisioned Black/Pylint installation.
        timeout: Total wall-clock budget in seconds across every subprocess.

    Returns:
        Ordered check results, actual versions/scopes, and failing identifiers.

    Raises:
        ValueError: The time budget is nonfinite or nonpositive.
    """
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be finite and positive")
    repo = repo.resolve()
    runner = _Commands(
        repo, time.monotonic() + timeout, _tool_environment(repo, tools_dir)
    )
    scope = runner.run(
        "scope",
        [
            "git",
            "ls-files",
            "--cached",
            "--others",
            "--exclude-standard",
            "-z",
            "--",
            "*.py",
        ],
    )
    files = _scope(repo, scope)
    interpreter = runner.run(
        "interpreter", ["poetry", "env", "info", "--executable"]
    )
    python = interpreter["stdout"].strip()
    if interpreter["passed"] and (
        not python or not Path(python).is_absolute() or "\n" in python
    ):
        interpreter.update(passed=False, stderr="Invalid Poetry interpreter")
    checks = [scope, interpreter]
    versions = {}
    for name, command in (
        ("python", [python, "--version"]),
        ("poetry", ["poetry", "--version"]),
        ("ruff", ["poetry", "run", "ruff", "--version"]),
        ("pytest", ["poetry", "run", "pytest", "--version"]),
        ("black", [python, "-m", "black", "--version"]),
        ("pylint", [python, "-m", "pylint", "--version"]),
    ):
        result = runner.run(
            f"version-{name}", command, tool=name in ("black", "pylint")
        )
        checks.append(result)
        versions[name] = result["stdout"].strip()
    for identifier, command in (
        ("poetry", ["poetry", "check", "--lock"]),
        ("ruff", ["poetry", "run", "ruff", "check", "."]),
        ("ruff-format", ["poetry", "run", "ruff", "format", "--check", "."]),
        ("pytest", ["poetry", "run", "pytest"]),
    ):
        checks.append(runner.run(identifier, command))
    checks.append(_whitespace_check(runner))
    for identifier, command in (
        (
            "black",
            [
                python,
                "-m",
                "black",
                "--check",
                "--workers=1",
                "--line-length=80",
                "--target-version=py39",
                *files["all"],
            ],
        ),
        (
            "pylint-runtime",
            [
                python,
                "-m",
                "pylint",
                *PYLINT_OPTIONS,
                *files["runtime"],
            ],
        ),
        (
            "pylint-all",
            [python, "-m", "pylint", *PYLINT_OPTIONS, *files["all"]],
        ),
    ):
        if scope["passed"] and interpreter["passed"]:
            result = runner.run(identifier, command, tool=True)
            if (
                identifier.startswith("pylint-")
                and result["returncode"] is not None
            ):
                result.update(
                    pylint_result(result["stdout"], result["returncode"])
                )
        else:
            result = {
                "id": identifier,
                "command": command,
                "passed": False,
                "returncode": None,
                "stdout": "",
                "stderr": "Python scope or interpreter unavailable",
            }
        checks.append(result)
    failed = [check["id"] for check in checks if not check["passed"]]
    return {
        "passed": not failed,
        "failed_checks": failed,
        "checks": checks,
        "versions": versions,
        "files": files,
    }


def main(argv: Optional[list[str]] = None) -> int:
    """Write full JSON evidence and print only the concise check summary."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--tools-dir", type=Path)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--json-output", "--output", type=Path)
    args = parser.parse_args(argv)
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be finite and positive")

    def interrupted(_number: int, _frame: Any) -> None:
        """Route a controller stop through active command group cleanup."""
        raise KeyboardInterrupt

    previous = signal.signal(signal.SIGTERM, interrupted)
    try:
        report = run_checks(args.repo, args.tools_dir, args.timeout)
    finally:
        signal.signal(signal.SIGTERM, previous)
    serialized = json.dumps(report, indent=2, allow_nan=False)
    if args.json_output:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(serialized + "\n", encoding="utf-8")
        print(
            json.dumps(
                {key: report[key] for key in ("passed", "failed_checks")}
            )
        )
    else:
        print(serialized)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
