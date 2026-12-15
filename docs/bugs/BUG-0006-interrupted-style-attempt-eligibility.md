# BUG-0006: An interrupted style repair loses its remaining attempts

| Field | Value |
| --- | --- |
| ID | BUG-0006 |
| Status | resolved |
| Severity | moderate |
| Discovered | 2026-12-15 |
| Updated | 2026-12-15 |
| Component | Ralph attempt reservation and resume |
| Tested revision | `c8f6789278a599d536bbf97d5f85562e340efe50` plus uncommitted runner implementation on `feat-ralph-task-runner` |
| Affected revisions | New uncommitted runner implementation; no published/default-branch runner is implicated |
| Discovery source | Fresh independent read-only review during implementation |
| Related work | [Runner limits](../RALPH.md#limits-blockers-and-resume); no GitHub issue |

## Summary and impact

When a task has consumed five normal attempts and is eligible for up to three
Black/Pylint-only repairs, the initial implementation clears its `style_only`
flag before calling the model. An authentication or process failure in that
call consumes one style attempt and stops the queue. Explicit resume then
cannot reserve either of the two remaining style attempts because the saved
eligibility flag is false.

Severity is moderate: it prevents an authorized repair after a recoverable
interruption. It does not permit changes outside the style-only scope or bypass
checks/publication. Resetting counters is not a valid workaround; the controller
must preserve truthful eligibility and consumed budgets. No library or
accounting behavior is affected.

Recovery also needs the original pre-style tree. Replacing that audit baseline
after an interrupted attempt could hide its partial edits from the next
style-scope audit. The fix and regression cover preservation of both eligibility
and that baseline across state reloads.

## Expected behavior and contract

The [approved runner plan](../plans/ralph-task-runner.md) permits three additional
style-only attempts and requires explicit answer-based resume to preserve
counts and elapsed time. An interrupted reserved attempt remains consumed,
but it must not erase eligibility for the remaining repairs when the last
completed quality report still has only Black/Pylint failures. Subsequent
evidence of other failures must still remove that eligibility.

## Reproduction

The regression `test_interrupted_style_attempt_retains_remaining_repair_allowance`
in [test_ralph_policy.py](../../tests/test_ralph_policy.py) sets five normal
attempts consumed, Black/Pylint-only eligibility, and an unused style budget;
then injects a model authentication failure. It persists/reloads state and
reserves the next style repair.

```sh
poetry run pytest tests/test_ralph_policy.py::test_interrupted_style_attempt_retains_remaining_repair_allowance -q
```

The development environment is macOS with Python 3.11.4. The failure is
simulated without live credentials or model access.

## Actual versus expected results

The focused regression produced **1 failed** because reloaded `style_only` was
false. One failed model call left `style_attempts=1` and
`style_only=False`. The next attempt is rejected as exhausted, although two of
the three style attempts remain. Expected: preserve style-only eligibility
across the interruption, retain the consumed count of one, and allow the next
style-only reservation after explicit resume, subject to the time budget.
After the fix, the persisted state has normal attempts 5, style attempts 1,
and `style_only=True`; reserving the second style repair succeeds and advances
its count to 2.

## Evidence and cause

The initial [attempt method](../../scripts/ralph.py) reset `style_only` before
launching Codex. [reserve_attempt](../../scripts/ralph_state.py) needs that flag
to authorize any post-normal-budget repair. An exception before a new quality
report therefore replaced the last valid eligibility decision with an
unconditional false value.

## Suggested resolution

Implemented: preserve the last completed quality report's style eligibility
until new evidence supersedes it. An approved scope proposal or passing quality
report clears eligibility, while a failed quality report recomputes it from the
actual failed gates. Reserve and persist the consumed attempt before model
execution, and continue enforcing the read-only style-scope audit and all
validation/review gates. New non-style failures must still end eligibility.
Persist `style_base` before the first style model call and reuse that original
tree for remaining style attempts so their combined edits remain in audit scope.

## Regression criteria

- [x] An interrupted first style repair leaves one attempt consumed and permits
  a second style reservation after state is persisted/reloaded.
- [x] Recovery preserves the five consumed normal attempts.
- [ ] End-to-end explicit resume also preserves elapsed time for this case.
- [ ] Completed non-style failure evidence revokes style eligibility; neither
  interruption nor resume increases the three-attempt limit.
- [x] The next style-scope audit includes partial edits from the interrupted
  attempt by comparing against the persisted original style baseline.

## Resolution and verification

- Fix reference: [65ed8d18986731ada4dc3a4226707f52c72acb51](https://github.com/JayThadeshwar/strat-build-tool/commit/65ed8d18986731ada4dc3a4226707f52c72acb51).
- Regression test: Named above and observed failing before the fix.
- Additional regression:
  `test_style_audit_includes_partial_changes_left_by_interrupted_attempt` in the
  same file initially failed with a missing `style_base` (`KeyError`), then
  passed after the baseline was persisted and reused.
- Checks performed: Focused command above produced **1 failed** before the fix.
  After the fix, `poetry run pytest tests/test_ralph_policy.py
  tests/test_ralph_blockers.py tests/test_ralph_state.py -q` produced
  **18 passed**, including the eligibility regression. After the baseline
  regression/fix, the same combined command produced **19 passed**.
  Final verification passed; see the record below.
- Remaining limitations: Live authentication recovery is not established by a
  deterministic simulated process failure.
- Availability: Committed on `feat-ralph-task-runner`; not merged or released.
- Final verification: [2026-12-15 quality and review record](../plans/ralph-task-runner.md#verification)
  covers the committed fix, including 374 passing tests and both strict Pylint
  scopes. Historical reproduction results above remain unchanged.

## History

- 2026-12-15: Independent review identified loss of style eligibility across an
  interrupted model call; implementation and deterministic regression started.
- 2026-12-15: Preserved eligibility until superseding evidence; recorded failing
  and passing regression results. Status remains in-progress pending final
  gates and an immutable fix reference.
- 2026-12-15: Resolved at `65ed8d18986731ada4dc3a4226707f52c72acb51` after
  final quality gates and independent review; branch remains unmerged.
