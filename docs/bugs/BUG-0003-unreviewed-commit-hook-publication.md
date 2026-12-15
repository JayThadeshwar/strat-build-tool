# BUG-0003: Commit hooks can publish changes outside the verified task tree

| Field | Value |
| --- | --- |
| ID | BUG-0003 |
| Status | resolved |
| Severity | high |
| Discovered | 2026-12-15 |
| Updated | 2026-12-15 |
| Component | `scripts/ralph.py` task publication |
| Tested revision | `c8f6789278a599d536bbf97d5f85562e340efe50` plus uncommitted new Ralph implementation and regression test on `feat-ralph-task-runner` |
| Affected revisions | The uncommitted runner implementation tested during development; no released or existing default-branch runner is implicated |
| Discovery source | Offline real-Git integration regression during implementation |
| Related work | [Runner plan](../plans/ralph-task-runner.md); no dedicated GitHub issue |

## Summary and impact

A real Git pre-commit hook can change and stage a task file after Ralph has
checked and reviewed the candidate tree. The initial implementation then
committed and pushed the hook's different content without validating it against
the reserved publication tree. This bypasses the controller's final-diff gate,
so severity is high for the supported development workflow.

The reproduction uses an isolated local bare Git remote, passing deterministic
model/check fakes, and a hook that overwrites `result.txt`. No project remote or
financial result was touched. This defect is in new, uncommitted tooling; it is
not evidence of a previously released library or accounting regression.

## Expected behavior and contract

[WORKFLOW.md](../WORKFLOW.md#commit-push-and-hand-off) requires checks and review
to cover the final changes before pushing. The
[approved runner plan](../plans/ralph-task-runner.md) assigns the controller
ownership of those gates; an agent or a Git hook cannot change the verified
artifact and retain its approval. Publication must stop if the committed tree
or working-tree state differs from the candidate that passed validation.

## Reproduction

The regression is
`test_commit_hook_cannot_publish_unreviewed_changes` in
[test_ralph_integration.py](../../tests/test_ralph_integration.py).
It ran on macOS with Python 3.11.4. Model and quality subprocesses are faked;
Git worktrees, commits, hooks, and the temporary bare remote are real. No market
data, hosted Git service, or model access is required.

Run from the repository root:

```sh
poetry run pytest tests/test_ralph_integration.py::test_commit_hook_cannot_publish_unreviewed_changes -q
```

The test creates a pre-commit hook with this behavior:

```sh
#!/bin/sh
printf 'unreviewed hook change\n' > result.txt
git add result.txt
```

After successful fake implementation/check/review stages, the real commit runs
that hook. The test independently expects a `Stop`, stopped queue state, and no
`test-result` branch on the isolated bare remote.

## Actual versus expected results

Before the fix, the exact focused command produced **1 failed in 1.07s**, with
`DID NOT RAISE <class 'scripts.ralph_state.Stop'>`. The runner completed and
published the task branch containing `unreviewed hook change`.

Expected: stop publication and leave the remote task branch absent. A local
commit created before detecting the hook mutation must not be pushed merely
because the earlier candidate passed its checks.

## Evidence and cause

The regression establishes that the committed content differs from the
validated candidate. Inspection of the initial publication path in
[scripts/ralph.py](../../scripts/ralph.py) showed that it checked the candidate
before `git commit`, then saved the resulting commit and pushed without a
post-commit tree/working-tree comparison. The missing post-commit comparison is
verified for this reproduction. Other hook behavior has not been exhaustively
audited.

## Suggested resolution

Reserve the tree that passed checks/review, compare the resulting commit's tree
and working-tree fingerprint after Git hooks run, and stop before push on any
change. Preserve truthful state and evidence so an explicit resume cannot
silently publish a mutated artifact. Existing successful publication and retry
paths must continue to use the verified commit.

## Regression criteria

- [x] A hook that changes and stages `result.txt` causes a `Stop`, stopped queue,
  and no remote task branch.
- [ ] Unchanged verified task content can still commit and push successfully.
- [ ] Retrying an interrupted push reuses the verified commit and rejects later
  file changes without resetting the implementation budget.
- [ ] Existing backtesting regressions remain unchanged; no financial API,
  accounting, or metric contract changes are introduced.

## Resolution and verification

- Fix reference: [65ed8d18986731ada4dc3a4226707f52c72acb51](https://github.com/JayThadeshwar/strat-build-tool/commit/65ed8d18986731ada4dc3a4226707f52c72acb51).
  Publication compares the actual commit's `HEAD^{tree}` with the reserved
  `publication_tree`, then compares the current working-tree fingerprint with
  the verified fingerprint before pushing. The controller also checks
  fingerprints across validation and review.
- Regression test: Added at the path/name above and observed failing before
  implementation of the post-commit validation.
- Checks performed: The exact focused regression command failed as recorded
  above, then passed after the fix: **1 passed in 0.59s**.
  Final verification passed; see the record below.
- Remaining limitations: Live model and hosted-remote publication are outside
  this deterministic reproduction. The runner is not a security boundary
  against arbitrary hostile local code.
- Availability: Committed on `feat-ralph-task-runner`; not merged or released.
- Final verification: [2026-12-15 quality and review record](../plans/ralph-task-runner.md#verification)
  covers the committed fix, including 374 passing tests and both strict Pylint
  scopes. Historical reproduction results above remain unchanged.

## History

- 2026-12-15: Reproduced a post-validation hook mutation reaching an isolated
  bare remote. Recorded the failing regression and began post-commit tree and
  working-tree verification.
- 2026-12-15: Implemented post-commit verification and observed the same focused
  regression pass. Status remains in-progress until final gates and a fix
  commit reference are recorded.
- 2026-12-15: Resolved at `65ed8d18986731ada4dc3a4226707f52c72acb51` after
  final quality gates and independent review; branch remains unmerged.
