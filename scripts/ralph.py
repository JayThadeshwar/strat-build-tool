"""Manually invoked, bounded local Codex task queue controller."""

import argparse
import json
import shlex
import shutil
import signal
import sys
import time
from pathlib import Path
from types import FrameType
from typing import Optional

from scripts.quality import infrastructure_failure
from scripts.ralph_process import Processes
from scripts.ralph_state import (
    STYLE_CHECKS,
    Stop,
    atomic_json,
    atomic_text,
    digest,
    initialize,
    locked,
    new_task,
    note_blocker,
    note_blockers,
    pause,
    quality_blockers,
    remaining,
    reserve_attempt,
)

TRUSTED_ROOT = Path(__file__).resolve().parent.parent
PROTECTED = ("scripts/ralph",)


def task_answers(task: dict, answers: list[dict]) -> list[dict]:
    """Select explicit clarifications belonging to this independent task."""
    return [answer for answer in answers if answer.get("task_id") == task["id"]]


def task_prompt(task: dict, answers: list[dict], mode: str) -> str:
    """Supply current task evidence, never a resumed conversation transcript."""
    amendments = "\n".join(
        item["markdown"] + "\nAcceptance: " + item["acceptance"]
        for item in task["amendments"]
    )
    return f"""Implement this approved task in the existing isolated branch.
Read AGENTS.md, docs/WORKFLOW.md and required context. Follow TDD for behavior.
The controller owns branch creation, quality gates, review, commit and push.
Do not create/switch branches, commit, push, merge, launch another reviewer,
change Git configuration, or edit controller scripts/ralph*. Do not alter or read controller state outside this worktree.
Do not weaken checks or tests. Do not edit quality gates merely to pass them.
Use only this task's scope. If blocked, return a stable concrete blocker ID.
Proposals must be directly necessary small work completable in one session,
with reason and acceptance criteria; no API/accounting/architecture changes.
Do not implement a proposal until the controller approves it. kind=amend adds
scope to this task; kind=add queues a fresh task (requires id and typed branch).
Return the required JSON. A done status never substitutes for controller checks.
Attempt mode: {mode}. In style mode ONLY remediate Black/Pylint findings;
do not change behavior, assertions, dependencies, or gate configuration.
Approved task:\n{task["approved_markdown"]}
Approved amendments:\n{amendments}
User clarifications:\n{json.dumps(task_answers(task, answers))}
Current verification feedback:\n{task["feedback"]}
Report TDD commands and observed red/green outcomes in tdd, or explain why
this task has no behavior changes. In plan report the reused/created plan or
why none was needed. In utilities report search and reuse evidence. In bugs
identify report IDs/status or explicitly no qualifying defects. The reviewer
will verify these fields. Keep summary factual and PR-ready.
"""


class Runner:
    """Advance a queue with durable reservations before every
    external action.
    """

    def __init__(self, repository: Path, root: Path, state: dict):
        self.repository = repository
        self.root = root
        self.state = state

    def save(self) -> None:
        """Atomically persist the complete journal checkpoint."""
        self.state["updated_at"] = time.time()
        atomic_json(self.root / "state.json", self.state)

    def prepare(self, task: dict, process: Processes) -> Optional[Path]:
        """Refresh the default and wait until prerequisites are
        provably merged.
        """
        branch = process.refresh_default(self.repository)
        task["default_branch"] = branch
        for prerequisite in task["depends_on"]:
            dependency = next(
                item
                for item in self.state["tasks"]
                if item["id"] == prerequisite
            )
            commit = dependency.get("commit")
            if (
                not commit
                or process.run(
                    [
                        "git",
                        "merge-base",
                        "--is-ancestor",
                        commit,
                        f"origin/{branch}",
                    ],
                    self.repository,
                    check=False,
                ).returncode
            ):
                self.state.update(
                    status="waiting",
                    reason=(
                        f"Dependency {prerequisite} is not merged into {branch}"
                    ),
                )
                return None
        worktree = self.root / "worktrees" / task["id"]
        if "base" not in task:
            task["base"] = process.git(
                self.repository, "rev-parse", f"origin/{branch}"
            )
            self.save()
        if not worktree.exists():
            process.git(
                self.repository,
                "worktree",
                "add",
                "-b",
                task["branch"],
                str(worktree),
                task["base"],
            )
        actual_branch = process.git(worktree, "branch", "--show-current")
        if actual_branch != task["branch"]:
            raise Stop("Task worktree is on an unexpected branch")
        task["worktree"] = str(worktree)
        return worktree

    def guard(self, task: dict, process: Processes, worktree: Path) -> None:
        """Reject unauthorized commits and protected controller/gate
        mutations.
        """
        expected = task.get("commit", task["base"])
        if process.git(worktree, "rev-parse", "HEAD") != expected:
            raise Stop("Agent changed HEAD; controller alone may commit")
        paths = process.git(worktree, "diff", "--name-only", task["base"])
        untracked = process.git(
            worktree, "ls-files", "--others", "--exclude-standard"
        )
        for path in (paths + "\n" + untracked).splitlines():
            if path.startswith(PROTECTED):
                raise Stop(f"Protected controller/instruction change: {path}")
            if (worktree / path).is_symlink():
                raise Stop(f"Changed symlink requires human inspection: {path}")

    def quality(self, task: dict, process: Processes, worktree: Path) -> dict:
        """Run trusted gates externally; never trust agent self-
        reported passes.
        """
        tools_dir = self.root / "quality-tools"
        process.run(
            ["poetry", "install", "--no-root", "--with", "dev"], worktree
        )
        if not task.get("bootstrapped"):
            if not (tools_dir / "pylint").exists():
                process.run(
                    [
                        "poetry",
                        "run",
                        "python",
                        "-m",
                        "pip",
                        "install",
                        "--disable-pip-version-check",
                        "--no-cache-dir",
                        "--target",
                        str(tools_dir),
                        "black==26.12.0",
                        "pylint==4.2.0",
                    ],
                    worktree,
                )
            task["bootstrapped"] = True
            self.save()
        report_path = self.root / "reports" / f"{task['id']}-quality.json"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        result = process.run(
            [
                sys.executable,
                str(TRUSTED_ROOT / "scripts" / "quality.py"),
                "--repo",
                str(worktree),
                "--tools-dir",
                str(tools_dir),
                "--timeout",
                str(remaining(task, time.time())),
                "--json-output",
                str(report_path),
            ],
            worktree,
            check=False,
        )
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
            if report["passed"] != (result.returncode == 0):
                raise Stop("Quality process/report disagreement")
            required = {
                "poetry",
                "ruff",
                "ruff-format",
                "pytest",
                "git-diff",
                "black",
                "pylint-runtime",
                "pylint-all",
            }
            checks = report["checks"]
            identifiers = [check["id"] for check in checks]
            if not required <= set(identifiers) or len(set(identifiers)) != len(
                identifiers
            ):
                raise Stop("Quality report lacks required checks")
            failed = [check["id"] for check in checks if not check["passed"]]
            if (
                any(not isinstance(check["passed"], bool) for check in checks)
                or report["failed_checks"] != failed
                or report["passed"] is not (not failed)
            ):
                raise Stop("Inconsistent quality check evidence")
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise Stop(
                "Missing or malformed controller quality report"
            ) from error
        task["quality"] = report
        unavailable = [
            check["id"] for check in checks if infrastructure_failure(check)
        ]
        if unavailable:
            raise Stop(
                "Quality infrastructure failure requires explicit resume: "
                + ", ".join(unavailable)
            )
        return report

    def proposal(self, task: dict, process: Processes, proposal: dict) -> None:
        """Permit at most three independently assessed, bounded
        scope changes.
        """
        if self.state["additions"] >= 3:
            raise Stop("Queue-wide limit of three scope additions reached")
        if proposal["kind"] not in {"add", "amend"}:
            raise Stop("Unknown scope proposal kind")
        if not all(
            proposal[key].strip()
            for key in ("markdown", "reason", "acceptance")
        ):
            raise Stop("Scope proposal lacks Markdown, reason or acceptance")
        proposal_record = {
            "task": task["id"],
            "proposal": proposal,
            "created_at": time.time(),
            "status": "assessing",
        }
        self.state.setdefault("proposals", []).append(proposal_record)
        self.save()
        assessment = process.codex(
            Path(task["worktree"]),
            f"""
Read-only scope authorization assessment. Do not edit or run another reviewer.
Approve ONLY when this proposal directly supports the approved task, is small,
bounded and completable in one session, and introduces no major/API/accounting/
architecture changes. Ambiguity or missing evidence MUST fail closed.
Approved task: {task["approved_markdown"]}
Proposal: {json.dumps(proposal)}
Return approved=true only if all constraints are verified, findings=[] then.
""",
            review=True,
        )
        proposal_record.update(assessment=assessment, status="assessed")
        self.save()
        if not assessment["approved"] or assessment["findings"]:
            raise Stop("Scope requires user approval: " + assessment["reason"])
        record = {
            **proposal,
            "assessment": assessment,
            "created_at": time.time(),
        }
        if proposal["kind"] == "amend":
            task["amendments"].append(record)
        else:
            if any(
                item["id"] == proposal["id"]
                or item["branch"] == proposal["branch"]
                for item in self.state["tasks"]
            ):
                raise Stop("Added task duplicates an existing id or branch")
            addition = new_task(
                {
                    "id": proposal["id"],
                    "branch": proposal["branch"],
                    "depends_on": [task["id"]],
                    "origin": record,
                },
                proposal["markdown"]
                + "\n\nAcceptance:\n"
                + proposal["acceptance"],
            )
            self.state["tasks"].append(addition)
        self.state["additions"] += 1
        self.save()

    def review(self, task: dict, process: Processes, worktree: Path) -> dict:
        """Inspect the full actual task diff in a fresh read-only Codex pass."""
        return process.codex(
            worktree,
            f"""Read AGENTS.md and docs/WORKFLOW.md.
Review all changes against base {task["base"]}, including staged, unstaged and
untracked files. Read-only: no edits, branches, commits, pushes or nested review.
Check correctness, task acceptance, duplicated helpers, altered assertions,
independent expectations, generated/unrelated files, and gate tampering.
Return approved=true only when the complete task is satisfied, required evidence
is adequate, and there are no actionable findings. Return concrete findings
with reproduction and expected/observed behavior. Supply blocker_ids as stable
path:symbol:violated-contract identifiers, independent of wording, severity or
numbering. Each finding needs an ID; approved clean reviews use empty IDs.
Significant findings require bug reports; tell the implementer to persist them.
Approved task: {task["approved_markdown"]}
Amendments: {json.dumps(task["amendments"])}
User clarifications: {json.dumps(task_answers(task, self.state["answers"]))}
TDD evidence:
{task.get("implementation", {}).get("tdd", "")}
Controller quality results: {json.dumps(quality_summary(task["quality"]))}
""",
            review=True,
            formal=True,
        )

    @staticmethod
    def tree_fingerprint(process: Processes, worktree: Path) -> str:
        """Fingerprint the complete intended tree, including untracked files."""
        paths = process.git(
            worktree,
            "ls-files",
            "--cached",
            "--others",
            "--exclude-standard",
            "-z",
        ).split("\0")
        contents = []
        for name in sorted(set(paths)):
            if not name:
                continue
            path = worktree / name
            if path.is_file():
                contents.append(
                    (name, path.stat().st_mode, path.read_bytes().hex())
                )
        return digest(json.dumps(contents))

    def publish(self, task: dict, process: Processes, worktree: Path) -> None:
        """Commit and push only after verified gates; write a ready
        PR description.
        """
        if not task.get("verified"):
            raise Stop(
                "Publication prohibited before controller gates and review"
            )
        self.guard(task, process, worktree)
        if self.tree_fingerprint(process, worktree) != task["verified_tree"]:
            task["verified"] = False
            raise Stop("Task files changed after verification; rerun checks")
        process.git(worktree, "add", "--all")
        staged_tree = process.git(worktree, "write-tree")
        committed_tree = process.git(worktree, "rev-parse", "HEAD^{tree}")
        if staged_tree != committed_tree:
            # Reserve this commit's parent and tree before any commit action.
            # A reviewed repair can follow an earlier failed publication.
            task["publication_parent"] = task.get("commit", task["base"])
            task["publication_tree"] = staged_tree
            task["status"] = "committing"
            self.save()
            process.git(
                worktree, "commit", "-m", f"{task['branch']}: {task['id']}"
            )
            task["commit"] = process.git(worktree, "rev-parse", "HEAD")
            self.save()
        elif not task.get("commit"):
            raise Stop("Task produced no changes to publish")
        if (
            process.git(worktree, "rev-parse", "HEAD^{tree}") != staged_tree
            or self.tree_fingerprint(process, worktree) != task["verified_tree"]
        ):
            raise Stop("Commit hook changed the verified task tree")
        if (
            process.git(worktree, "branch", "--show-current") != task["branch"]
            or process.git(worktree, "rev-parse", "HEAD") != task["commit"]
        ):
            raise Stop("Commit hook changed the task branch or commit")
        remote_ref = f"refs/heads/{task['branch']}"
        published_ref = f"{task['commit']}\t{remote_ref}"
        if (
            process.git(worktree, "ls-remote", "--heads", "origin", remote_ref)
            != published_ref
        ):
            process.git(
                worktree,
                "push",
                "--set-upstream",
                "origin",
                f"{remote_ref}:{remote_ref}",
            )
        if (
            process.git(worktree, "ls-remote", "--heads", "origin", remote_ref)
            != published_ref
        ):
            raise Stop("Published remote ref differs from the reviewed commit")
        if (
            process.git(worktree, "branch", "--show-current") != task["branch"]
            or process.git(worktree, "rev-parse", "HEAD") != task["commit"]
        ):
            raise Stop("Push hook changed the task branch or commit")
        task.setdefault("published_at", time.time())
        destination = self.root / "reports" / f"{task['id']}-PR.md"
        atomic_text(destination, pr_description(task))
        task["pr_description"] = str(destination)
        task["status"] = "published-awaiting-pr"
        self.save()

    def attempt(self, task: dict, process: Processes, worktree: Path) -> bool:
        """Run one reserved implementation, controller checks and
        fresh review.
        """
        mode = reserve_attempt(task)
        task["status"] = "implementing"
        task["verified"] = False
        self.save()
        style_base = None
        if mode == "style":
            if "style_base" not in task:
                process.git(worktree, "add", "--all")
                task["style_base"] = process.git(worktree, "write-tree")
                self.save()
            style_base = task["style_base"]
        remote_before = process.git(worktree, "ls-remote", "--heads", "origin")
        implementation = process.codex(
            worktree, task_prompt(task, self.state["answers"], mode)
        )
        self.guard(task, process, worktree)
        if (
            process.git(worktree, "ls-remote", "--heads", "origin")
            != remote_before
        ):
            raise Stop(
                "Remote refs changed during implementation; "
                "inspect before proceeding"
            )
        if style_base is not None:
            style_review = process.codex(
                worktree,
                f"""Read-only audit.
Inspect git diff {style_base} including new files. Approve ONLY changes solely
remediating Black/Pylint diagnostics without altering behavior, tests,
dependency or gate configuration, or approved scope. Ambiguity must fail closed.
Previous failures: {task["feedback"]}
Return approved=true and no findings only if these constraints are met.
""",
                review=True,
            )
            self.guard(task, process, worktree)
            if not style_review["approved"] or style_review["findings"]:
                raise Stop("Style-only attempt exceeded its permitted scope")
        task["implementation"] = implementation
        status = implementation["status"]
        if status == "propose":
            if implementation["proposal"] is None or mode == "style":
                raise Stop("Missing or disallowed scope proposal")
            task["style_only"] = False
            self.proposal(task, process, implementation["proposal"])
            task["feedback"] = "Proposal approved. Implement approved scope."
            return False
        if status == "blocked":
            blocker = implementation["blocker"].strip()
            if not blocker:
                raise Stop("Blocked response lacks concrete blocker")
            task["feedback"] = implementation["summary"]
            note_blocker(self.state, task, "implementation:" + blocker)
            self.state.update(status="stopped", reason=blocker)
            return False
        task["pending_verification"] = {
            "phase": "quality",
            "tree": self.tree_fingerprint(process, worktree),
        }
        self.save()
        return self.verify_pending(task, process, worktree)

    def verify_pending(
        self, task: dict, process: Processes, worktree: Path
    ) -> bool:
        """Retry interrupted gates for an unchanged candidate without an agent."""
        pending = task["pending_verification"]
        candidate_tree = pending["tree"]
        self.guard(task, process, worktree)
        if self.tree_fingerprint(process, worktree) != candidate_tree:
            task.pop("pending_verification")
            self.save()
            raise Stop("Candidate changed while verification was pending")
        if pending["phase"] == "quality":
            report = self.quality(task, process, worktree)
        else:
            report = task["quality"]
        if not report["passed"]:
            task.pop("pending_verification")
            failed = set(report["failed_checks"])
            task["style_only"] = bool(failed) and failed <= STYLE_CHECKS
            task["feedback"] = json.dumps(quality_summary(report))
            note_blockers(self.state, task, quality_blockers(report, worktree))
            return False
        task["style_only"] = False
        pending["phase"] = "review"
        self.save()
        review = self.review(task, process, worktree)
        self.guard(task, process, worktree)
        task["review"] = review
        if self.tree_fingerprint(process, worktree) != candidate_tree:
            raise Stop("Task files changed during checks or review")
        if not review["approved"] or review["findings"]:
            task.pop("pending_verification")
            task["feedback"] = json.dumps(review)
            note_blockers(
                self.state,
                task,
                ["review:" + item for item in review["blocker_ids"]],
            )
            return False
        task.update(
            verified=True, last_blocker=None, blocker_streak=0, last_blockers=[]
        )
        task["verified_tree"] = candidate_tree
        task.pop("pending_verification")
        self.save()
        return True

    def run_task(self, task: dict) -> bool:
        """Keep active accounting through setup, attempts, review
        and publication.
        """
        remaining(task, time.time())
        task["active_since"] = task["active_since"] or time.time()
        self.save()
        process = Processes(self.root, task)
        try:
            worktree = self.prepare(task, process)
            if worktree is None:
                return False
            self.recover_commit(task, process, worktree)
            while not task.get("verified"):
                advance = (
                    self.verify_pending
                    if task.get("pending_verification")
                    else self.attempt
                )
                if advance(task, process, worktree):
                    break
                self.save()
                if self.state["status"] == "stopped":
                    return False
            self.publish(task, process, worktree)
            return True
        finally:
            pause(task, time.time())
            self.save()

    def recover_commit(
        self, task: dict, process: Processes, worktree: Path
    ) -> None:
        """Recognize only the exact controller-reserved commit after
        interruption.
        """
        if task["status"] == "committing":
            head = process.git(worktree, "rev-parse", "HEAD")
            expected = task.get("commit", task["base"])
            if head != expected:
                parent = process.git(worktree, "rev-parse", "HEAD^")
                tree = process.git(worktree, "rev-parse", "HEAD^{tree}")
                if (
                    parent != task.get("publication_parent", task["base"])
                    or tree != task["publication_tree"]
                ):
                    raise Stop(
                        "Unexpected commit after interrupted publication"
                    )
                task["commit"] = head
                self.save()
        self.guard(task, process, worktree)

    def run(self) -> None:
        """Stop the whole sequential queue on blockers; never
        silently resume.
        """
        if self.state["status"] in {"stopped", "waiting"}:
            raise Stop("Queue paused; use resume --answer before run")
        if self.state["status"] == "running" or any(
            task["active_since"] is not None for task in self.state["tasks"]
        ):
            self.state.update(
                status="stopped",
                reason="Previous controller ended unexpectedly; ensure its "
                "workers are stopped, then use resume --answer",
            )
            self.save()
            raise Stop(self.state["reason"])
        self.state["status"] = "running"
        self.save()
        for task in self.state["tasks"]:
            if digest(task["approved_markdown"]) != task["approved_sha256"]:
                raise Stop("Approved task snapshot integrity failure")
            if task["status"] == "published-awaiting-pr":
                continue
            try:
                if not self.run_task(task):
                    return
            except (Stop, OSError, ValueError) as error:
                self.state.update(status="stopped", reason=str(error))
                self.save()
                raise Stop(str(error)) from error
        self.state["status"] = "complete"
        self.save()


def quality_summary(report: dict) -> dict:
    """Keep prompts bounded while retaining exact scopes, scores and
    failures.
    """
    checks = []
    for check in report["checks"]:
        entry = {
            key: check[key]
            for key in ("id", "passed", "command", "returncode", "score")
            if key in check
        }
        if not check["passed"]:
            entry["stdout"] = check.get("stdout", "")[-6000:]
            entry["stderr"] = check.get("stderr", "")[-2000:]
        checks.append(entry)
    return {
        "checks": checks,
        "files": report.get("files", {}),
        "versions": report.get("versions", {}),
        "failed_checks": report["failed_checks"],
    }


def pr_description(task: dict) -> str:
    """Fill template sections using actual checks and reviewed task evidence."""
    quality = task["quality"]
    evidence = task["implementation"]
    checks = "\n".join(
        f"- `{shlex.join(item.get('command', [item['id']]))}`: "
        f"{'passed' if item['passed'] else 'failed'}"
        + (f"; score {item['score']}" if "score" in item else "")
        for item in quality["checks"]
    )
    return f"""## Change

{evidence["summary"]}

## Validation

- TDD evidence: {evidence["tdd"]}
{checks}
- Tool versions: `{json.dumps(quality.get("versions", {}))}`.
- Fresh ephemeral read-only Codex review covered all changes from
  `{task["base"]}` before commit `{task["commit"]}`: approved with no findings.
- Live market-data integration was not run; offline checks passed.
- Full diagnostics and identical Pylint options/file scopes are retained in
  the local `{task["id"]}-quality.json` report.

## Workflow

Followed `docs/WORKFLOW.md` with fresh ephemeral implementation processes on
`{task["branch"]}`. The controller performed validation, commit and push.

- [x] Independent task started in fresh sessions on its own task branch.
- [x] Plan suitability reviewed: {evidence["plan"]}
- [x] Existing utility search/reuse reviewed: {evidence["utilities"]}
- [x] Fresh review found no weakened assertions or unrelated/generated files.
- [x] Controller checks and independent review passed before commit/push.

## Bug tracking

{evidence["bugs"]}

- [x] Independent review verified significant findings were addressed and
  required reports/index entries were persisted, when applicable.
- [x] Independent review verified reported resolutions and identified remaining
  limitations, when applicable.
"""


def _interrupted(number: int, _frame: Optional[FrameType]) -> None:
    """Route termination through bounded worker cleanup and durable stopping."""
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    raise KeyboardInterrupt(f"Controller received signal {number}")


def main(argv: Optional[list[str]] = None) -> int:
    """Run the explicit local CLI; no scheduler or background
    service is installed.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--state-dir", type=Path)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("init").add_argument("queue", type=Path)
    commands.add_parser("run")
    commands.add_parser("status")
    commands.add_parser("resume").add_argument("--answer", required=True)
    arguments = parser.parse_args(argv)
    repository = arguments.repo.resolve()
    root = (arguments.state_dir or repository / ".ralph").resolve()
    try:
        with locked(root):
            if arguments.command == "init":
                state = initialize(arguments.queue.resolve(), root, repository)
            else:
                state = json.loads(
                    (root / "state.json").read_text(encoding="utf-8")
                )
                if state["repository"] != str(repository):
                    raise Stop("Queue belongs to a different repository")
            runner = Runner(repository, root, state)
            if arguments.command == "run":
                for executable in ("git", "codex", "poetry"):
                    if not shutil.which(executable):
                        raise Stop(f"Required executable missing: {executable}")
                previous_handler = signal.signal(signal.SIGTERM, _interrupted)
                try:
                    runner.run()
                except KeyboardInterrupt as error:
                    state.update(
                        status="stopped",
                        reason=str(error) or "Controller interrupted",
                    )
                    runner.save()
                    raise Stop(state["reason"]) from error
                finally:
                    signal.signal(signal.SIGTERM, previous_handler)
            elif arguments.command == "resume":
                if not arguments.answer.strip():
                    raise Stop("Resume requires a nonempty answer")
                active_task = next(
                    (
                        task
                        for task in state["tasks"]
                        if task["status"] != "published-awaiting-pr"
                    ),
                    None,
                )
                if active_task is None:
                    raise Stop("No pending task needs a clarification")
                state["answers"].append(
                    {
                        "task_id": active_task["id"],
                        "answer": arguments.answer,
                        "at": time.time(),
                    }
                )
                state.update(status="ready", reason="")
                for task in state["tasks"]:
                    pause(task, time.time())
                    task.update(
                        last_blocker=None, blocker_streak=0, last_blockers=[]
                    )
                runner.save()
            print(json.dumps(state, indent=2))
            return 0 if state["status"] not in {"stopped", "waiting"} else 1
    except (Stop, OSError, ValueError) as error:
        print(f"Ralph stopped: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
