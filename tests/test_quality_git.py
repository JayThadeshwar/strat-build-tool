"""Check whitespace with real Git while keeping optional tooling synthetic."""

import subprocess
import sys

import pytest
from test_quality import lint_report
from test_ralph_integration import git_at

from scripts import quality


@pytest.fixture(name="git_quality_repo")
def local_git_quality(tmp_path, monkeypatch):
    """Run Git against a local repository and replace only unrelated tools."""
    git_at(tmp_path, "init", "-q")
    git_at(tmp_path, "config", "user.name", "Quality Test")
    git_at(tmp_path, "config", "user.email", "quality@example.invalid")
    (tmp_path / "core.py").write_text('"""Baseline."""\n', encoding="utf-8")
    (tmp_path / ".gitignore").write_text("ignored/\n", encoding="utf-8")
    git_at(tmp_path, "add", ".")
    git_at(tmp_path, "commit", "-qm", "baseline")
    execute = quality._execute

    def commands(command, **options):
        if command[0] == "git":
            return execute(command, **options)
        if "--executable" in command:
            output = sys.executable
        elif "pylint" in command and "--version" not in command:
            output = lint_report()
        else:
            output = "tool evidence"
        return subprocess.CompletedProcess(command, 0, output, "")

    monkeypatch.setattr(quality, "_execute", commands)
    return tmp_path


@pytest.mark.parametrize("state", ["untracked", "staged", "unstaged"])
def test_whitespace_failure_is_repairable_without_staging(
    git_quality_repo, state
):
    """Every candidate file is checked without changing the caller's index."""
    repo = git_quality_repo
    target = repo / "new document.md"
    if state == "unstaged":
        target.write_text("baseline\n", encoding="utf-8")
        git_at(repo, "add", target.name)
        git_at(repo, "commit", "-qm", "document")
    target.write_text("trailing whitespace \n", encoding="utf-8")
    if state == "staged":
        git_at(repo, "add", target.name)
    index = (repo / ".git" / "index").read_bytes()
    status = git_at(repo, "status", "--porcelain")
    report = quality.run_checks(repo)
    assert report["passed"] is False
    assert report["failed_checks"] == ["git-diff"]
    result = next(c for c in report["checks"] if c["id"] == "git-diff")
    assert result["returncode"] == (3 if state == "untracked" else 2)
    assert "new document.md:1: trailing whitespace" in result["stdout"]
    assert quality.infrastructure_failure(result) is False
    assert (repo / ".git" / "index").read_bytes() == index
    assert git_at(repo, "status", "--porcelain") == status


def test_clean_untracked_and_ignored_files_pass(git_quality_repo):
    """Ignored data stays outside validation and clean new documents pass."""
    repo = git_quality_repo
    (repo / "clean.md").write_text("clean\n", encoding="utf-8")
    (repo / "binary.dat").write_bytes(b"\x00binary data \n")
    ignored = repo / "ignored"
    ignored.mkdir()
    (ignored / "data.txt").write_text("ignored whitespace \n", encoding="utf-8")
    assert quality.run_checks(repo)["passed"] is True


@pytest.mark.parametrize(
    "failure", ["inventory", "timeout", "fatal", "missing"]
)
def test_untracked_check_failure_keeps_infrastructure_evidence(
    git_quality_repo, monkeypatch, failure
):
    """Unavailable child checks cannot hide behind tracked whitespace errors."""
    repo = git_quality_repo
    (repo / "core.py").write_text('"""Trailing.""" \n', encoding="utf-8")
    (repo / "new.md").write_text("clean\n", encoding="utf-8")
    execute = quality._execute

    def commands(command, **options):
        is_inventory = "ls-files" in command and "*.py" not in command
        if failure == "inventory" and is_inventory:
            return subprocess.CompletedProcess(command, 128, "", "git failed")
        if "--no-index" in command:
            if failure == "missing":
                (repo / "new.md").unlink()
            if failure == "timeout":
                raise subprocess.TimeoutExpired(command, 1, stderr="partial")
            if failure == "fatal":
                return subprocess.CompletedProcess(
                    command, 128, "", "git failed"
                )
        return execute(command, **options)

    monkeypatch.setattr(quality, "_execute", commands)
    index = (repo / ".git" / "index").read_bytes()
    report = quality.run_checks(repo)
    result = next(c for c in report["checks"] if c["id"] == "git-diff")
    assert report["passed"] is False
    assert "core.py:1: trailing whitespace" in result["stdout"]
    assert quality.infrastructure_failure(result) is True
    expected = {
        "inventory": "git failed",
        "fatal": "git failed",
        "timeout": "timed out",
        "missing": "Could not access",
    }
    assert expected[failure] in result["stderr"]
    assert (repo / ".git" / "index").read_bytes() == index
