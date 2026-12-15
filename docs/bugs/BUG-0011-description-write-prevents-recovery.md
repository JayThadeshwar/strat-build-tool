# BUG-0011: A failed PR-description write leaves publication unrecoverable

| Field | Value |
| --- | --- |
| ID | BUG-0011 |
| Status | resolved |
| Severity | moderate |
| Discovered | 2026-12-15 |
| Updated | 2026-12-15 |
| Component | Ralph publication report persistence and resume |
| Tested revision | `c8f6789278a599d536bbf97d5f85562e340efe50` plus uncommitted runner on `feat-ralph-task-runner` |
| Affected revisions | New uncommitted runner; no released/default-branch runner implicated |
| Discovery source | Fresh independent review with injected report-write failure |
| Related work | [Runner handoff contract](../RALPH.md#evidence-and-isolation); no GitHub issue |

## Summary and impact

Initial publication sets `published-awaiting-pr` after pushing but before saving
the required copy-ready PR description. If writing that file raises `OSError`,
the stopped state can still persist the terminal task status without a report.
A one-task queue then rejects resume because no pending task remains; a longer
queue skips the incomplete task.

Severity is moderate: the already-pushed code can be valid, but the requested
handoff is missing and the normal recovery path cannot finish it. It does not
create a PR or alter library/accounting behavior. New uncommitted tooling is
affected, not a known hosted publication incident.

## Expected behavior and contract

The [workflow handoff](../WORKFLOW.md#commit-push-and-hand-off) and approved
runner scope require a completed PR description along with the pushed branch.
Terminal success must include durable report creation. A failure after push
must remain retryable without recreating commits, spending new implementation
attempts, or pretending the remote push did not occur.

## Reproduction

The independent reviewer injected `OSError` from `Path.write_text` after a
successful push. Its structured finding ID is
`scripts/ralph.py:Runner.publish:durable-pr-description-before-completion`.
The parameterized regression
`test_report_failure_after_push_can_resume_without_republishing` in
[test_ralph_recovery.py](../../tests/test_ralph_recovery.py) covers write and
atomic-replace failure. The macOS environment uses Python 3.11.4. Run:

```sh
poetry run pytest tests/test_ralph_recovery.py -q
```

## Actual versus expected results

Observed in the injected review probe: `published-awaiting-pr` persisted without
the description, and a single-task queue could not resume because it had no
pending task. Expected: an explicit incomplete publication/report state, followed
by successful report retry using the existing verified commit and attempt count.
Before the fix, the `[write]` case found terminal status despite failed report
creation; the `[replace]` case found no atomic replacement was attempted. With
the two BUG-0010 cases, the suite produced **4 failed, 4 passed in 5.84s**.

## Evidence and cause

The initial [publication method](../../scripts/ralph.py) assigned terminal status
before writing the description. Error persistence retained that status, while
run/resume logic treated it as complete. Report creation was therefore outside
the effective durable-completion boundary.

## Suggested resolution

Implemented: a shared atomic-text writer flushes, fsyncs, and replaces the report
before terminal status is assigned. JSON persistence reuses the same writer.
The task stays retryable when either write or replacement fails. Retry verifies
the remote already contains the expected commit and avoids another push, commit,
or implementation attempt before finishing the report.

## Regression criteria

- [x] An injected description-write failure leaves the task explicitly pending
  completion and permits answer-based resume.
- [x] Retry saves the required description without an extra commit or
  implementation attempt.
- [x] Terminal `published-awaiting-pr` state implies a saved report path/file.

## Resolution and verification

- Fix reference: [65ed8d18986731ada4dc3a4226707f52c72acb51](https://github.com/JayThadeshwar/strat-build-tool/commit/65ed8d18986731ada4dc3a4226707f52c72acb51).
- Regression tests: The two parameterized cases named above.
- Checks performed: The initial write-failure probe and red suite result above.
  After fixes, `poetry run pytest tests/test_ralph_recovery.py
  tests/test_ralph_integration.py tests/test_ralph_state.py -q` produced
  **22 passed in 12.99s**, preserving exactly one commit, push, and implementation
  attempt through each report retry. Targeted Ruff and whitespace checks passed;
  Final verification passed; see the record below.
- Remaining limitations: A completed branch push remains a remote side effect
  when local report persistence fails; status must report that partial outcome.
- Availability: Committed on `feat-ralph-task-runner`; not merged or released.
- Final verification: [2026-12-15 quality and review record](../plans/ralph-task-runner.md#verification)
  covers the committed fix, including 374 passing tests and both strict Pylint
  scopes. Historical reproduction results above remain unchanged.

## History

- 2026-12-15: Independent review identified terminal state before durable report
  creation; retryable handoff persistence and regression work started.
- 2026-12-15: Added atomic report writes before terminal status and verified
  write/replace failure recovery without duplicate publication or attempts.
- 2026-12-15: Resolved at `65ed8d18986731ada4dc3a4226707f52c72acb51` after
  final quality gates and independent review; branch remains unmerged.
