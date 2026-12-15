# BUG-0010: A commit hook can switch branches and publish the wrong ref

| Field | Value |
| --- | --- |
| ID | BUG-0010 |
| Status | resolved |
| Severity | high |
| Discovered | 2026-12-15 |
| Updated | 2026-12-15 |
| Component | Ralph post-commit branch and push verification |
| Tested revision | `c8f6789278a599d536bbf97d5f85562e340efe50` plus uncommitted runner on `feat-ralph-task-runner` |
| Affected revisions | New uncommitted runner; no released/default-branch runner implicated |
| Discovery source | Fresh independent review with modeled Git refs, followed by real-Git regression work |
| Related work | [BUG-0003](BUG-0003-unreviewed-commit-hook-publication.md) and [BUG-0005](BUG-0005-stale-commit-after-revalidation.md) cover other publication transitions |

## Summary and impact

A pre-commit hook running `git switch -c scratch` can move the worktree to a
different branch before the commit. The verified content is committed there,
while the configured task branch remains at its base. Initial publication
checks compare trees but do not recheck branch identity after hooks: they can
pass, push the unchanged task branch, and record the scratch commit as published.

Severity is high because the pushed ref does not match the reported reviewed
commit. This is distinct from a hook changing file content; correct tree content
on the wrong ref still violates publication. The finding concerns new tooling,
not library/accounting behavior or an actual project-remote incident.

## Expected behavior and contract

The [workflow](../WORKFLOW.md#commit-push-and-hand-off) requires a focused task
branch and truthful commit/push evidence. The controller must verify branch
identity after hooks and ensure the remote task ref matches the reserved
reviewed commit; otherwise stop before reporting publication.

## Reproduction

The independent reviewer modeled a hook switching to `scratch` during commit.
Its structured finding ID is
`scripts/ralph.py:Runner.publish:pushed-ref-must-match-reviewed-commit`.
Real temporary-Git coverage now lives in
[test_ralph_recovery.py](../../tests/test_ralph_recovery.py):
`test_branch_switching_commit_hook_never_claims_publication` installs the hook,
and `test_remote_ref_must_match_reviewed_commit` simulates remote ref rollback.
The macOS environment uses Python 3.11.4. Run:

```sh
poetry run pytest tests/test_ralph_recovery.py -q
```

## Actual versus expected results

Initial modeled outcome: scratch contains the new reviewed commit, the task
branch still points at its base, that old task branch is pushed, and the new
scratch commit is recorded as published. Expected: branch mismatch stops the
queue without publishing the wrong task ref. The real-Git hook regression
failed with `DID NOT RAISE` before the fix. The remote-ref regression likewise
failed because rollback to an unexpected commit was accepted. With the two
BUG-0011 cases, the suite produced **4 failed, 4 passed in 5.84s** before fixes.

## Evidence and cause

The initial [publication method](../../scripts/ralph.py) checked branch identity
before committing, then compared trees after hooks but pushed `task["branch"]`
without verifying its ref against the captured HEAD. A tree check cannot detect
the branch/ref mismatch in this scenario.

## Suggested resolution

Implemented: check local branch and commit identity before and after push, and
require the exact remote OID from `ls-remote` to equal the verified task commit.
Skip a duplicate push only if the remote already matches. Preserve local evidence
for explicit recovery; do not switch branches or force-push to conceal the hook.

## Regression criteria

- [x] A real branch-switching hook stops before an incorrect remote task ref is
  published.
- [x] Successful publication records the same commit as the remote task branch.
- [x] Existing hook-content and interrupted-push recovery regressions pass.

## Resolution and verification

- Fix reference: [65ed8d18986731ada4dc3a4226707f52c72acb51](https://github.com/JayThadeshwar/strat-build-tool/commit/65ed8d18986731ada4dc3a4226707f52c72acb51).
- Regression tests: The two cases named above, with independent actual Git refs.
- Checks performed: Modeled review evidence followed by the failing real-Git
  cases recorded above. After fixes, `poetry run pytest
  tests/test_ralph_recovery.py tests/test_ralph_integration.py
  tests/test_ralph_state.py -q` produced **22 passed in 12.99s**. Targeted Ruff
  and `git diff --check` passed;
  final verification passed; see the record below.
- Remaining limitations: Git hooks are arbitrary local code; these guards are
  workflow integrity checks, not a hostile-code security boundary.
- Availability: Committed on `feat-ralph-task-runner`; not merged or released.
- Final verification: [2026-12-15 quality and review record](../plans/ralph-task-runner.md#verification)
  covers the committed fix, including 374 passing tests and both strict Pylint
  scopes. Historical reproduction results above remain unchanged.

## History

- 2026-12-15: Independent review identified post-hook branch identity missing
  from publication verification; real-Git regression and fix started.
- 2026-12-15: Added branch/OID checks around publication and verified the
  failing-then-passing hook and remote-ref cases.
- 2026-12-15: Resolved at `65ed8d18986731ada4dc3a4226707f52c72acb51` after
  final quality gates and independent review; branch remains unmerged.
