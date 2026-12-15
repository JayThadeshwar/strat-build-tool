# Running an approved local task queue

Ralph is a manually started local controller for Codex CLI development tasks.
Start it only when the user explicitly requests a Ralph run. Approval of a
task, plan or queue alone is insufficient; otherwise work directly under
[WORKFLOW.md](WORKFLOW.md).
It runs approved Markdown tasks sequentially in the user's selected order,
creates a separate branch and worktree for each, and launches a fresh ephemeral
agent for every implementation iteration. It owns checks, review, commit, push,
and completed PR-description preparation. [WORKFLOW.md](WORKFLOW.md) remains the
source of truth for repository policy; this guide describes queue automation.

This tool does not change the backtesting library or its metrics. It does not
create or merge PRs, deploy, or provide an unattended background service.
Publication means the branch was pushed and a copy-ready PR description saved;
it does not mean a PR exists, is merged, or that remote CI passed.

## Prepare and start

Run on macOS/Linux from the repository root with Python, Git, Poetry, and Codex
CLI available. The controller uses POSIX process/lock facilities; Windows is
not supported by this implementation.
Codex must be authenticated and Git must have permission to push task branches
to the repository. GitHub CLI is not required. Preflight failures stop the
queue; missing tools or authentication are not waived. Dependency/tool
installation and remote Git and Codex operations need network access.

Write task Markdown using [the template](tasks/TEMPLATE.md). Include approved
scope, observable acceptance criteria, constraints, and any dependency. Large
tasks use an existing suitable plan or create one under `docs/plans/`; a queue
entry does not itself make a small task require a plan.

A queue is JSON version 1. Task IDs use kebab case, branch names use the
repository's `<type>-<kebab-case-description>` convention, and Markdown paths
are relative to the queue JSON file:

```json
{
  "version": 1,
  "tasks": [
    {
      "id": "quality-gate",
      "path": "quality-gate-pilot.md",
      "branch": "chore-quality-gate",
      "depends_on": []
    }
  ]
}
```

Dependencies name earlier task IDs. The controller preserves list order rather
than reordering tasks. A dependency's published commit must be an ancestor of
the refreshed default branch before a dependent task starts. The controller
never merges it. Squash merges do not preserve that ancestry; the runner waits
for explicit resolution/evidence rather than assuming equivalent code landed.
Independent tasks may proceed after a preceding task is published.

After the runner itself is merged, the approved
[pilot queue](tasks/pilot-queue.json) pins development tools and adds CI using
the existing shared quality script. This pilot remains queued until that merge;
providing its task file does not claim it has been executed:

```sh
poetry run python -m scripts.ralph init docs/tasks/pilot-queue.json
poetry run python -m scripts.ralph status
poetry run python -m scripts.ralph run
```

`init` records the approved queue; `run` starts processing it. Inspect `status`
after any interruption. Global `--repo PATH` and `--state-dir PATH` options go
before the command, for example:

```sh
poetry run python -m scripts.ralph --state-dir /private/tmp/ralph-state status
```

Use the same state directory for every command in a run. The default is
`<repo>/.ralph`, which Git ignores. Do not initialize a new state directory to
escape a stopped task's limits.

## Limits, blockers, and resume

Each task has up to five implementation attempts and up to three extra repair
attempts reserved for Black/Pylint-only failures. Additional repair attempts
do not authorize feature changes or fixes to other failed gates. The task's
3,600-second budget includes setup, implementation, validation, review, and
publication. It is not a separate budget for each stage.

Repairable check/review failures can receive another fresh implementation
attempt within the task's limits. The same blocker on two consecutive attempts
stops the entire queue. An implementation agent reporting `blocked`, unavailable
tools/authentication, malformed evidence, integrity failures, and exhausted
budgets stop immediately and require an explicit answer before resuming. An
agent's completion claim cannot turn a failed gate into success.
Repeat detection compares individual diagnostic identities across consecutive
attempts. One common issue stops the queue even if other findings change;
distinct A, B, A failures do not count as consecutive repeats. Known pytest,
Black, and Pylint diagnostics use parsed identities; unrecognized/incomplete
output falls back to normalized command output and exit status. Review findings
carry separate stable blocker IDs supplied by the reviewer. These identities
are best-effort matching, not proof that two failures have the same root cause.
Malformed evidence still blocks completion, and attempt/time limits still apply.
An empty set of currently runnable jobs is not proof that the queue completed;
it can mean a stopped task or a prerequisite awaiting merge.

Resolve the recorded blocker and provide an explicit answer:

```sh
poetry run python -m scripts.ralph resume --answer "Describe the resolution or clarification."
poetry run python -m scripts.ralph run
```

`resume` records the answer and clears a stopped/waiting condition; it does not
execute work. It preserves attempts, elapsed budget, and amendment history.
An answer does not replenish an exhausted budget or waive required checks.
An interrupted style repair consumes its reserved attempt but retains the last
quality report's eligibility for remaining style-only attempts. New quality
evidence can revoke that eligibility; resume cannot authorize feature changes
through the style budget.
The style audit retains its original pre-repair tree across interruptions, so
partial edits from an earlier attempt remain included in later audits.
State is durable across restarts, so repeated `run` calls cannot silently reset
a failed task. Inspect recorded evidence before resolving an interrupted
publication; do not assume a retry means nothing reached GitHub.

SIGTERM triggers active process-group cleanup and saves a stopped queue while
the controller still holds its lock. A restart that finds a saved `running`
state or active task clock stops before launching another worker. After SIGKILL
or a host failure, cleanup cannot be guaranteed: ensure prior workers are stopped
before answering `resume`. Resume charges interrupted wall time and retains
attempt limits; it does not itself prove that an orphaned worker was stopped.

## Bounded scope amendments

Across the whole queue, at most three small directly related task additions or
scope expansions may be approved. Each must fit one session and support the
approved work; major public API, accounting, or architecture changes require
separate user direction. The implementation agent proposes an addition or
amendment with Markdown, a reason, and acceptance criteria, plus the task
identity/branch where applicable.

A fresh read-only assessor checks the proposal against those boundaries before
the controller records and applies it. Recorded amendments retain their reason
and added acceptance criteria. Neither an agent's proposal nor an assessor's
approval bypasses task validation, implementation limits, or final review.

## Evidence and isolation

The controller creates each task branch/worktree from the refreshed actual
remote default branch. It preserves the invoking checkout and never force
pushes. A worker receives the task, repository instructions, and current-task
evidence, not an inherited implementation conversation. New implementation
attempts, scope assessors, and reviewers use separate ephemeral invocations.
Resume answers are tagged with the current task ID; only that task's answers
are included in its worker prompt.

Implementation agents edit their task worktree and leave evidence. The
controller runs the shared quality gate, reads the result, and launches a fresh
read-only review of the full task diff. Formal review uses two fresh read-only
calls within the same task budget: `codex exec review` retains original prose,
then ordinary `codex exec` assesses that review and task evidence into a
structured result. The formal review call does not use `--output-schema`;
the installed CLI returns prose, as recorded in
[BUG-0007](bugs/BUG-0007-review-prose-schema-assumption.md) and the
[upstream report](https://github.com/openai/codex/issues/38545). Scope/style
assessments use ordinary structured read-only calls. Missing output, malformed
assessment, or detected omitted findings stops the queue. Ralph reviews every
queued task even
though the general workflow retains its small-change review exception. Findings
must be addressed and the final changes checked/reviewed before publication.
The controller fills the repository PR template with observed validation and
review outcomes; worker self-attestation is insufficient. A successful task has
status `published-awaiting-pr`, with a saved `reports/<task-id>-PR.md` below the
state directory for the operator to copy when opening the PR.
That terminal status is assigned only after the description is saved atomically.
If report persistence fails after a successful push, explicit resume retries
the handoff using the verified commit and existing attempt count. A remote ref
already matching that commit is verified and reused without a duplicate push.

Runtime state, logs, evidence, and task worktrees live below the selected state
directory. Controller records are outside implementation worktrees. Atomic state
writes and a single-controller lock protect normal interruption/restart and
concurrent invocation; do not manually modify counters or run two controllers
against the same queue. Keep generated state and tool caches out of commits.

The default test suite uses deterministic subprocess fakes and never publishes
or downloads market data. Real model authentication, tool installation, and
remote pushes still require live verification in the operating environment.
Record those checks separately rather than inferring them from passing offline
tests. This controller automates trusted, approved repository
work; it is not a security boundary against hostile code or task instructions.
