# BUG-0019: Invalid later event bar bypasses rejection audit

| Field | Value |
| --- | --- |
| ID | BUG-0019 |
| Status | in-progress |
| Severity | moderate |
| Discovered | 2026-12-15 |
| Updated | 2026-12-15 |
| Component | event_execution.EventEngine.run |
| Tested revision | 72e6b1c79f859174b146c9948f5101abfb7f510b plus uncommitted Task3 event loop and regression test |
| Affected revisions | Initial uncommitted Task3 implementation only; predecessor has no event loop |
| Discovery source | Behavioral TDD, test_later_invalid_bar_retains_explicit_rejection_and_pending_target |
| Related work | Issue #6 Task3, canonical event-driven execution plan |

## Summary and impact

An invalid later bar raised correctly but left the event journal ending at the
previous bar's queued target. The audit omitted the failed execution outcome.
This affects callers inspecting failed-run journals, not successful metrics:
the runner still reports the configuration as failed. Moderate severity reflects
the incomplete causal audit and the available grid-error diagnostic.

## Expected behavior and contract

The [canonical plan](../plans/event-driven-execution.md#state-accounting-and-audit)
requires explicit rejection records. A bar-conversion failure after a queued
decision must preserve that decision and record the rejecting label, phase,
reason and parent instruction without applying a fill.

## Reproduction

macOS, Python 3.11.4, pandas 2.3.3; offline normalized two-row frame with
opens/closes `[100, infinity]` and timestamps January 1–2, 2024. The first
callback returns `StrategyDecision(CashTarget(100))`, using default EventConfig.
The tracked regression constructs these inputs independently:

```sh
poetry run pytest tests/test_event_execution.py::test_later_invalid_bar_retains_explicit_rejection_and_pending_target -q
```

## Actual versus expected results

Before the fix, the command reported one failure: the final journal kind was
`ACTION` (record 3, queue target on January 1), not `REJECTION` on January 2.
The ValueError for the invalid close was already correct. Expected a rejection
with its parent pointing to the pending decision, preserving pending context.

## Evidence and cause

Verified in the uncommitted implementation: `for bar in iter_bars(owned)`
constructed each bar before entering the loop body's exception boundary.
`OHLCVBar` validation therefore bypassed the rejection recorder. This was not
a defect in `iter_bars` or the predecessor ledger.

## Suggested resolution

Advance the existing bar iterator inside the audited boundary, retaining the
normalized index label for failed conversions. Link rejection to the current
pending or active instruction. Do not change shared loader/bar validation.

## Regression criteria

- [x] Invalid later close records REJECTION at the correct label and retains
  its pending target and parent decision.
- [x] Existing invalid-open/close cases still reject; successful next-open
  execution and legacy validation remain independently covered.

## Resolution and verification

- Fix reference: Local Task3 changes in `event_execution.py`; controller must
  supply the immutable fix reference after publication before marking resolved.
- Regression test: Named above in `tests/test_event_execution.py`.
- Checks performed: Command above failed once with ACTION versus REJECTION,
  then passed once after moving iterator advancement and linking the rejection.
- Remaining limitations: Invalid dataset-level indices cannot carry a valid bar
  label; these fail before execution and are reported by grid failure metadata.
- Availability: Local uncommitted work only; no merge, release or CI claim.

## History

- 2026-12-15: Reproduced during Task3, fixed locally, red/green evidence recorded;
  status remains in-progress pending controller verification and commit.
