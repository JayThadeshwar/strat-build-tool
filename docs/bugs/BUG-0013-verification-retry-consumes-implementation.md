# BUG-0013: Interrupted verification spends another implementation attempt

| Field | Value |
| --- | --- |
| ID | BUG-0013 |
| Status | resolved |
| Severity | moderate |
| Discovered | 2026-12-15 |
| Updated | 2026-12-15 |
| Component | Ralph pending verification recovery |
| Tested revision | `c8f6789278a599d536bbf97d5f85562e340efe50` plus uncommitted runner on `feat-ralph-task-runner` |
| Affected revisions | New uncommitted runner; no released/default-branch runner implicated |
| Discovery source | Fresh independent review with recovery probes |
| Related work | [BUG-0006](BUG-0006-interrupted-style-attempt-eligibility.md); no GitHub issue |

## Summary and impact

An interrupted quality/review phase resumes by reserving another implementation
attempt even when the candidate files are unchanged. After normal attempt five,
a temporary review failure therefore makes resume report exhausted attempts
instead of retrying verification. Review also reproduced the failure after a
successful first style repair. Severity is moderate: valid recovery is blocked;
checks and publication are not bypassed.

## Expected behavior and contract

The [runner plan](../plans/ralph-task-runner.md) distinguishes bounded
implementation attempts from verification within the same task time budget.
Explicit resume must preserve counts and retry a pending phase for the unchanged
candidate, not require an unnecessary implementation attempt.

## Reproduction

The independent reviewer exercised a fifth implementation with passing quality
followed by temporary review failure, then explicit resume. It also tested the
same transition after a style repair. The parameterized
`test_pending_verification_resumes_without_another_implementation` in
[test_ralph_verification.py](../../tests/test_ralph_verification.py) covers
`normal-review`, `style-review`, and `quality`. On macOS/Python 3.11.4:

```sh
poetry run pytest tests/test_ralph_verification.py -q
```

All three cases failed with exhausted implementation budget before the fix.
No project remote or financial inputs are needed.

## Actual versus expected results

Observed: `Implementation attempt budget exhausted` before retrying review,
despite unchanged files and remaining time. Expected: retry the saved pending
quality/review phase without incrementing implementation counters; changed files
must invalidate saved evidence.

## Evidence and cause

The initial [run loop](../../scripts/ralph.py) resumes all unverified tasks through
`attempt()`, which reserves implementation budget. It does not retain the
pending verification phase and candidate identity separately.

## Suggested resolution

Implemented: persist `pending_verification` with the quality/review phase and
candidate fingerprint before entering a gate. Resume the gate for unchanged
files without reserving implementation. Actual failed diagnostics/findings clear
the pending phase and return to ordinary repair; changed files stop and
invalidate the pending evidence.

## Regression criteria

- [x] Normal-attempt-five and style-repair interruptions can retry verification
  without a new implementation reservation.
- [ ] Changed candidates cannot reuse saved verification evidence.

## Resolution and verification

- Fix reference: [65ed8d18986731ada4dc3a4226707f52c72acb51](https://github.com/JayThadeshwar/strat-build-tool/commit/65ed8d18986731ada4dc3a4226707f52c72acb51).
- Regression test: The three parameterized cases named above.
- Checks performed: Focused command produced **3 failed** before the fix.
  Afterward, `poetry run pytest tests/test_ralph_verification.py
  tests/test_ralph_policy.py tests/test_ralph_integration.py -q` produced
  **18 passed**. Each new case asserts exactly one implementation call and
  preserved normal count 5/style count 0 or 1.
  Final verification passed; see the record below.
- Remaining limitations: Live tool recovery is separate from deterministic
  phase-state verification.
- Availability: Committed on `feat-ralph-task-runner`; not merged or released.
- Final verification: [2026-12-15 quality and review record](../plans/ralph-task-runner.md#verification)
  covers the committed fix, including 374 passing tests and both strict Pylint
  scopes. Historical reproduction results above remain unchanged.

## History

- 2026-12-15: Independent review found verification retry spending implementation
  budget; durable pending-phase recovery and regressions started.
- 2026-12-15: Persisted verification phases/candidates; all three new recovery
  regressions passed without extra implementation reservations.
- 2026-12-15: Resolved at `65ed8d18986731ada4dc3a4226707f52c72acb51` after
  final quality gates and independent review; branch remains unmerged.
