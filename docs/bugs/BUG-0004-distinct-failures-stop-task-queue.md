# BUG-0004: Distinct failures in one checker prematurely stop the task queue

| Field | Value |
| --- | --- |
| ID | BUG-0004 |
| Status | resolved |
| Severity | moderate |
| Discovered | 2026-12-15 |
| Updated | 2026-12-15 |
| Component | Ralph quality/review blocker tracking |
| Tested revision | `c8f6789278a599d536bbf97d5f85562e340efe50` plus uncommitted new Ralph implementation and blocker tests on `feat-ralph-task-runner` |
| Affected revisions | New uncommitted runner implementation; no published/default-branch runner is implicated |
| Discovery source | Controller inspection and deterministic regression during implementation |
| Related work | [Runner plan](../plans/ralph-task-runner.md); no dedicated GitHub issue |

## Summary and impact

The initial quality blocker identity contained failed checker names rather than
the individual failures. A `pytest` failure in test A followed by a different
failure in test B therefore looked like the same blocker on two consecutive
attempts. Ralph stopped the entire queue even though the original issue had
been resolved and the task still had attempt/time budget.

Severity is moderate: this interrupts an approved workflow prematurely, with
an explicit `resume --answer` as a workaround. It does not waive a quality gate,
weaken a test, or permit publication. The defect is in new tooling under
development and has no financial API or accounting impact.

## Expected behavior and contract

The [approved plan](../plans/ralph-task-runner.md) and
[runner limits](../RALPH.md#limits-blockers-and-resume) stop the queue when the
same blocker survives two consecutive attempts. Merely failing the same tool
does not establish that the same issue survived. A then B then A should not
trigger that consecutive-repeat rule. One issue common to successive attempts
should stop the queue even if other findings changed.

## Reproduction

[test_ralph_blockers.py](../../tests/test_ralph_blockers.py) supplies explicit
command diagnostics to the blocker tracker without invoking tools or models.
The representative sequence reports:

```text
attempt 1: pytest reports tests/test_example.py::test_a failed
attempt 2: pytest reports tests/test_example.py::test_b failed
```

Both reports have `failed_checks=["pytest"]`, but the identified failing tests
are different. The deterministic regression command is:

```sh
poetry run pytest tests/test_ralph_blockers.py -q
```

The development environment is macOS with Python 3.11.4. The initial command
produced **3 failed, 1 passed**: distinct pytest failures, different Pylint
symbols, and different Black filenames each collapsed to the corresponding
checker name. After the fix and one additional common-issue regression, the
same command produced **5 passed**.

## Actual versus expected results

The initial implementation generated `quality:pytest` for both attempts and
stopped on the second occurrence. Expected: record distinct diagnostic issue
identities, continue within existing limits, and require checks/review to pass
before publication. A repeated test A failure on the immediately following
attempt must still stop the queue.

## Evidence and cause

Inspection of the initial [controller](../../scripts/ralph.py) showed that it
formed the quality repeat key from sorted `failed_checks`. Its
[state tracker](../../scripts/ralph_state.py) correctly compared consecutive
keys, but those keys collapsed every failure from one tool into one issue.
This establishes the reported A-to-B failure mode without assuming that all
diagnostic wording differences represent different root causes.

## Suggested resolution

Implemented: track individual diagnostic issue IDs and compare consecutive
sets, stopping when any issue survives. Pytest uses `FAILED`/`ERROR` summary
lines; Black uses `would reformat` filenames. Pylint uses path, symbol, and
message, ignoring line/statistic changes and sharing identities across its two
scopes. Unrecognized output falls back to exit code, stdout, and stderr after
normalizing ANSI escapes, worktree roots, and elapsed-time text.

Review findings require stable `path:symbol:contract` blocker IDs separate from
explanatory prose. Identity matching is best effort; it is not proof of semantic
equivalence or proof that an issue was resolved. Every existing validation and
publication gate remains required.

## Regression criteria

- [x] Distinct pytest failures A then B then A continue within the ordinary
  attempt/time limits.
- [x] A common issue in consecutive diagnostic sets stops the whole queue even
  if the other findings differ.
- [x] Pylint diagnostic identity is stable across irrelevant location/statistic
  changes but distinguishes different diagnostics.
- [x] Unrecognized diagnostics distinguish fallback output; reviewer blocker
  IDs are separate from explanatory text in the required response schema.

## Resolution and verification

- Fix reference: [65ed8d18986731ada4dc3a4226707f52c72acb51](https://github.com/JayThadeshwar/strat-build-tool/commit/65ed8d18986731ada4dc3a4226707f52c72acb51).
- Regression tests: `tests/test_ralph_blockers.py`, including
  `test_distinct_pytest_failures_do_not_exhaust_repeated_blocker_limit`,
  `test_pytest_timing_and_other_new_failure_preserve_existing_identity`,
  `test_pylint_uses_diagnostic_identity_not_statistics_or_line_numbers`,
  `test_black_filenames_and_fallback_messages_distinguish_issues`, and
  `test_any_consecutive_issue_stops_even_with_new_companion_failure`.
- Checks performed: Exact focused command above changed from **3 failed,
  1 passed** to **5 passed**. The combined state, policy, and blocker suites
  produced **17 passed**.
  Final verification passed; see the record below.
- Remaining limitations: Diagnostic and model-provided IDs cannot establish
  semantic identity perfectly; malformed evidence still blocks completion.
- Availability: Committed on `feat-ralph-task-runner`; not merged or released.
- Final verification: [2026-12-15 quality and review record](../plans/ralph-task-runner.md#verification)
  covers the committed fix, including 374 passing tests and both strict Pylint
  scopes. Historical reproduction results above remain unchanged.

## History

- 2026-12-15: Identified distinct pytest failures being collapsed into the same
  repeat key and began diagnostic-level blocker tracking with regressions.
- 2026-12-15: Implemented diagnostic identities and consecutive-set matching;
  recorded failing/passing focused tests. Status remains in-progress pending
  final gates and an immutable fix reference.
- 2026-12-15: Resolved at `65ed8d18986731ada4dc3a4226707f52c72acb51` after
  final quality gates and independent review; branch remains unmerged.
