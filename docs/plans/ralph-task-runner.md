# Ralph task runner implementation plan

## Approved scope

Build a manually started local Codex CLI controller for a user-approved queue
of Markdown tasks. Process tasks sequentially in the selected order. Each task
starts from the refreshed default branch in its own branch and worktree; each
implementation iteration, scope assessor, and reviewer uses a fresh ephemeral
agent process. The controller, rather than an agent's completion claim, owns
validation, state transitions, commit, push, and copy-ready PR-description
preparation.

This is development tooling. Existing backtesting APIs, accounting, metrics,
data contracts, dependency manager, and supported Python declaration stay intact.
Do not merge PRs, deploy, or treat an unmerged prerequisite as completed code.

## Acceptance criteria

- A versioned JSON queue references approved task Markdown with scope,
  acceptance criteria, constraints, branch names, and explicit dependencies.
  The controller validates inputs and preserves the user's queue order.
- Preflight checks tools, authentication, repository state, and required
  dependencies. Each task has an isolated worktree and fresh Codex processes;
  implementation agents do not commit, push, or waive gates.
- Persist state atomically with one controller lock. Keep runtime state, logs,
  and worktree artifacts out of commits and controller state outside each
  implementation agent's writable workspace.
- Enforce at most five implementation attempts plus three additional repair
  attempts limited to Black/Pylint failures. A task's 3,600-second budget covers
  implementation, checks, review, and publication. Repeating the same blocker
  on two consecutive attempts stops the whole queue. Explicit answer-based resume
  preserves counts and elapsed time; restarting does not reset a failed task.
- Allow at most three small, directly related task additions or scope expansions
  across the entire queue. Record the reason and added acceptance criteria.
  A fresh read-only assessor must validate each proposal. Each addition must fit
  one session and exclude major public API, accounting, or architecture changes.
- Reuse the workflow's exact quality policy through a shared executable check
  implementation. Include tracked and relevant untracked Python files, Black
  compatibility, and identical runtime/full Pylint options with both unrounded
  scores strictly above 9.5 and no error/fatal diagnostics.
- Require passing checks and a fresh read-only review of the final task diff
  before the controller commits and pushes. Prepare a fully completed repository
  PR template and report actual results. Publication means a pushed branch and
  copy-ready PR description; it does not mean a PR exists, is merged, or passed
  remote CI. GitHub CLI and automatic PR creation are outside the approved scope.
- Provide a task template and a pilot queue for intentionally pinning development
  tools, formalizing the quality command, and adding CI in a later task. The
  runner implementation supplies the shared quality script and existing
  temporary bootstrap; it does not incidentally install persistent dev tools.

## Implementation sequence

1. Read repository contracts and inspect existing process, quality, and test
   helpers. Add failing offline tests for queue/state invariants and gate
   boundaries before implementing the corresponding behavior.
2. Implement the quality script and machine-readable evidence using the current
   workflow recipe, retaining tool provisioning outside the repository.
3. Implement queue validation, durable state, worktree management, fresh agent
   process boundaries, attempt/time limits, stop/resume, and publication gates.
4. Add the operator guide, task template, approved pilot task and queue, ignore
   rules, and focused links from the repository's existing context documents.
5. Run focused offline tests and all repository gates. Exercise available local
   CLI paths. Record live CLI/auth/publication checks as passed only when run.
6. Obtain the required fresh read-only review, address findings, rerun affected
   gates, then commit/push and hand off with the completed PR template.

## Risks and verification

Use deterministic fakes for Codex, Git, subprocess failures, and time so
normal tests neither call a model nor publish. Cover exhausted budgets,
duplicate blockers, malformed output, interrupted publication, invalid queues,
dependency commits awaiting merge, scope-amendment rejection, lock contention, and
resume without counter resets. Do not derive expected outcomes from the
controller's own acceptance predicates.

Live Codex authentication and remote pushes depend on host permissions and
installed tools. These require observed evidence and must remain reported as
blocked or untested when unavailable.
The controller is workflow automation for approved local tasks, not a security
boundary against arbitrary hostile repository code or an unattended service.

## Status

Implementation is complete, verified, and committed on `feat-ralph-task-runner`
at [65ed8d18986731ada4dc3a4226707f52c72acb51](https://github.com/JayThadeshwar/strat-build-tool/commit/65ed8d18986731ada4dc3a4226707f52c72acb51).
BUG-0003 through BUG-0018 are resolved on that revision, with their historical
reproduction and focused regression evidence retained in the reports. The
branch is not merged or released. The [quality/CI pilot](../tasks/quality-gate-pilot.md)
remains queued until the runner reaches the default branch.

## Verification

On 2026-12-15, the final implementation tree committed as
`65ed8d18986731ada4dc3a4226707f52c72acb51` passed:

```sh
poetry run python -m scripts.quality \
  --tools-dir /private/tmp/strat-build-lint-hrroxosu \
  --json-output /private/tmp/strat-build-three-fixes-quality.json
```

The retained local JSON report records successful Poetry lock, Ruff lint and
format, pytest (**374 passed**), tracked/untracked Git whitespace, Black, and
both Pylint checks. Runtime scope contains all 13 non-test Python files in the
root, `strategies/`, and `scripts/`; full scope contains all 34 Python files,
including tests. Both use identical options from `scripts/quality.py` and have
no error/fatal diagnostics. Their unrounded scores are **9.805680119581465**
(runtime) and **9.731182795698924** (all Python), strictly above 9.5.

Recorded versions: Python 3.11.4, Poetry 2.1.3, Ruff 0.17.7, pytest 8.4.2,
Black 26.12.0, Pylint 4.2.0, and Astroid 4.4.1. Black uses the existing
80-column, Python 3.9 compatibility check. This is not a supported-version
matrix claim.

An independent full-feature review supplied by the user identified the final
three claims. After reproduction and fixes, a fresh scoped read-only Codex
review found no actionable defects in those changes. Earlier report sections
retain their actual review findings and repair evidence. Live model behavior,
remote publication, and limitations remain bounded by the individual reports;
passing offline checks does not establish deployment or a hostile-code security
boundary.
