# BUG-0020: Zero exposure retains fractional holdings and old-side protection

| Field | Value |
| --- | --- |
| ID | BUG-0020 |
| Status | resolved |
| Severity | high |
| Discovered | 2026-12-15 |
| Updated | 2026-12-15 |
| Component | event_execution._target_delta |
| Tested revision | 72e6b1c79f859174b146c9948f5101abfb7f510b plus uncommitted Task3 implementation and regression tests |
| Affected revisions | Uncommitted Task3 implementation; predecessor has no event loop |
| Discovery source | Controller-supplied independent review: event_execution.py:_target_delta:zero-target-flatness |
| Related work | Issue #6 Task3; BUG-0021 is a separate funding comparison defect |

## Summary and impact

A zero exposure target after a price change can leave a tiny signed holding,
retain entry basis and fail to invalidate old-side protection. The internal
fake protection can then cancel a fresh pending entry on the next bar. High
severity reflects incorrect execution and target cancellation, despite the
residual holding itself being numerically tiny. No native stops exist yet.

## Expected behavior and contract

The [canonical plan](../plans/event-driven-execution.md#state-accounting-and-audit)
requires zero targets to flatten, clear entry basis and invalidate old-side
protection. Exit fees must still be funded; flattening cannot borrow them.

## Reproduction

macOS, Python 3.11.4, pandas 2.3.3. Offline normalized opens/closes
`[100, 100.01, 101.23, 101.23]`, daily labels January 1–4, 2024, capital 1000,
zero fees. Decisions are `CashTarget(333)`, `ExposureTarget(0)`, then
`CashTarget(100)`. The fake opening protection fires on day 4 unless invalidated.
The regression also covers negative targets, 10 bps and both conflict policies.

```sh
poetry run pytest tests/test_event_execution.py -q -k 'zero_fraction_at_changed_price_invalidates_old_protection or flat_target_still_rejects_unfunded_exit_fees'
```

## Actual versus expected results

Before the fix, all eight changed-price cases failed exact flatness: quantity
was `4.440892098500626e-16` for longs and its negative for shorts, rather than
zero. The original implementation classified the exit as a reduction and kept
the entry basis. Expected a close fill exactly negating the held quantity,
cleared basis, invalidated protection and a successful next-open fresh entry.
Both unfunded-exit cases already rejected as required.

## Evidence and cause

Verified in `event_execution.py`: the general exposure equation converted
marked notional back to quantity through division by the changed price. This
round trip did not recover the exact held units. `FillLedger` correctly treated
the supplied unequal delta as a reduction; its accounting need not change.
The engine's existing invalidation path requires actual closing or reversal.

## Suggested resolution

For zero exposure, negate the held quantity directly and validate the resulting
exit fee against equity before passing the delta to the existing ledger. Keep
small genuinely nonzero targets and ledger fill semantics unchanged.

## Regression criteria

- [x] Exact zero quantity, zero marked/unrealized value and cleared basis after
  a changing-price exit, for long/short holdings with zero and positive fees.
- [x] Both conflict policies invalidate old-side protection and allow the fresh
  close decision to execute at the next open, with no spurious protection exit.
- [x] Closing fill negates the entry units exactly and charges its actual fee.
- [x] Both typed zero targets reject an exit fee of 1000 against equity 750.

## Resolution and verification

- Fix reference: [6c1568d6e9eb2d215df131691291bab02c6e7ac9](https://github.com/JayThadeshwar/strat-build-tool/commit/6c1568d6e9eb2d215df131691291bab02c6e7ac9),
  containing `_target_delta`'s exact zero-fraction closing branch.
- Regression tests: The two named tests in the command above.
- Checks performed: Combined new-boundary run before the fix reported 10 failed,
  5 passed (eight failures belong to this report); identical command after the
  fix reported 15 passed. The event execution/protection/ledger/interface suite
  then passed all 224 tests. Full command evidence is in the task handoff.
- Final verification: The controller verified the candidate published as
  `6c1568d`: all 715 tests and the full quality gate passed. Runtime/all-files
  Pylint scores were 9.72334004024145 / 9.68659420289855, with zero error/fatal
  diagnostics. Fresh independent full-task review approved without findings.
- Remaining limitations: Protection is an internal fake-tested seam, not native
  stop submission or pricing. Existing research-model exclusions remain.
- Availability: Merged into main at `c4e25d2` through PR #21, including the
  resolution documentation. [Post-merge CI](https://github.com/JayThadeshwar/strat-build-tool/actions/runs/49560409393)
  passed. This does not claim a packaged release.

## History

- 2026-12-15: Review finding reproduced with eight failures, fixed locally and
  verified with independent regression assertions; awaiting controller commit.
- 2026-12-15: Marked resolved after full validation, independent review and
  verified publication of fix commit `6c1568d`.
