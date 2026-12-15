# BUG-0005: Revalidation can publish a stale commit after a failed push

| Field | Value |
| --- | --- |
| ID | BUG-0005 |
| Status | resolved |
| Severity | high |
| Discovered | 2026-12-15 |
| Updated | 2026-12-15 |
| Component | Ralph publication recovery |
| Tested revision | `c8f6789278a599d536bbf97d5f85562e340efe50` plus uncommitted runner implementation on `feat-ralph-task-runner` |
| Affected revisions | New uncommitted runner implementation; no previously published/default-branch runner is implicated |
| Discovery source | Fresh independent read-only review during implementation |
| Related work | [BUG-0003](BUG-0003-unreviewed-commit-hook-publication.md) concerns a different publication transition; no GitHub issue |

## Summary and impact

After a commit succeeds but its push fails, Ralph keeps the local commit for
retry. If the worktree then changes, loses verification, and passes a fresh
implementation/check/review cycle, the initial recovery path can retain the
old commit and push it instead of the newly verified changes. The current
verified changes remain uncommitted while the runner reports publication.

Severity is high because the published artifact and reported verification refer
to different changes. This differs from BUG-0003's hook mutation: here an old
reserved commit survives a later valid implementation cycle. The finding concerns
new development tooling, not the backtesting library or its financial results.

## Expected behavior and contract

[WORKFLOW.md](../WORKFLOW.md#commit-push-and-hand-off) and the
[runner plan](../plans/ralph-task-runner.md) require publishing the final tree
that passed checks and review. A retry may reuse an existing commit only while
it still represents that verified tree. A new verified tree must be committed
before its publication, or publication must stop with a concrete blocker.

## Reproduction

The deterministic [test_ralph_recovery.py](../../tests/test_ralph_recovery.py)
regressions use a temporary bare remote, synthetic task content, and fake
model/check responses. The relevant sequence is:

1. Implement/check/review a task and create its commit.
2. Fail the first push before updating the isolated remote.
3. Edit the worktree, resume explicitly, and observe invalidation of old
   verification.
4. Resume again and complete a new implementation/check/review cycle.
5. Inspect the content on the published branch and the local worktree.

The macOS development environment uses Python 3.11.4. Run:

```sh
poetry run pytest tests/test_ralph_recovery.py -q
```

The initial command produced **2 failed in 1.53s**. No project remote is required
by this reproduction.

## Actual versus expected results

`test_reverified_changes_create_followup_commit` found that `task["commit"]`
still equaled the old commit after revalidation. The new `correction.txt` file
contained the independently expected text `independently verified repair`,
but the old commit was published instead. Expected: publish the newly verified
content, or stop; do not report completion for the old artifact.

`test_interrupted_followup_commit_recovers_reserved_parent` expected an injected
interruption after a new repair commit, but no second commit was created, so
that interruption did not occur. The expected final publication has exactly two
ordinary commits, matching remote/local tree content, and a clean worktree.

## Evidence and cause

The initial [publication method](../../scripts/ralph.py) commits only when the
task has no saved commit. The old commit and `publication_tree` survive an edit
and subsequent verification cycle. Its comparisons can separately validate the
old commit against the old reserved tree and the new worktree against its new
fingerprint without checking that both represent the same artifact.

## Suggested resolution

Implemented: always stage the verified tree and compare it with the current
commit's tree. Create an ordinary follow-up commit when they differ. Reserve
`publication_parent` before committing so recovery can recognize an interrupted
follow-up by that parent and its reserved tree, rather than assuming every task
has only one commit above its base. Never amend, force-push, or discard the user's
edits. Unchanged-commit retries still reuse the verified commit without spending
another implementation attempt.

## Regression criteria

- [x] After a failed push and changed/revalidated content, publication includes
  the newly verified content or stops before updating the remote.
- [x] Successful publication leaves the worktree clean and records the commit
  corresponding to the reviewed final tree.
- [ ] An unchanged failed-push retry still reuses its verified commit without
  consuming another implementation attempt.
- [x] Interrupted initial and follow-up commits recover their reserved parent
  and tree without adding a duplicate commit.

## Resolution and verification

- Fix reference: [65ed8d18986731ada4dc3a4226707f52c72acb51](https://github.com/JayThadeshwar/strat-build-tool/commit/65ed8d18986731ada4dc3a4226707f52c72acb51).
- Regression tests: The two cases named above in `tests/test_ralph_recovery.py`,
  plus `test_interrupted_initial_commit_recovers_base_parent`. Follow-up
  interruption is parameterized for both before and after the second commit.
- Checks performed: Exact focused command above produced **2 failed in 1.53s**
  before the fix. After the fix and expanded interruption coverage, the same
  command produced **4 passed in 3.24s**.
  Final verification passed; see the record below.
- Remaining limitations: This report does not establish live hosted-remote
  publication behavior or audit every interruption boundary.
- Availability: Committed on `feat-ralph-task-runner`; not merged or released.
- Final verification: [2026-12-15 quality and review record](../plans/ralph-task-runner.md#verification)
  covers the committed fix, including 374 passing tests and both strict Pylint
  scopes. Historical reproduction results above remain unchanged.

## History

- 2026-12-15: Independent review identified stale publication state surviving
  revalidation; implementation and deterministic regression started.
- 2026-12-15: Implemented verified-tree publication and parent-aware recovery;
  recorded the failing regression and four passing recovery cases. Status
  remains in-progress pending final gates and an immutable fix reference.
- 2026-12-15: Resolved at `65ed8d18986731ada4dc3a4226707f52c72acb51` after
  final quality gates and independent review; branch remains unmerged.
