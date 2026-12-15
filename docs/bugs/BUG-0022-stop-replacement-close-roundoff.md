# BUG-0022: Reconstructed close rejects a valid stop replacement at equality

| Field | Value |
| --- | --- |
| ID | BUG-0022 |
| Status | resolved |
| Severity | moderate |
| Discovered | 2026-12-15 |
| Updated | 2026-12-15 |
| Component | `stop_lifecycle.StopLifecycle.submit` |
| Tested revision | `a20c65ac51bf890dca1744ef1ed140334cf0cdc2` plus uncommitted Task5A lifecycle/types/tests; failing `stop_lifecycle.py` SHA-256 `c7b2adffbfa470ced0abc512acd32caeaa3449ed3f44d8612626ffac7c41e585` |
| Affected revisions | Unpublished Task5A implementation only; native stops do not exist in the base revision |
| Discovery source | Implementation self-review and deterministic regression |
| Related work | Issue #6 Task5A; [native-stop plan](../plans/native-stops.md) |

## Summary and impact

A valid long absolute replacement equal to the observed close could reject
because the lifecycle reconstructed that close from rounded marked value.
This blocks the documented equality case for some ordinary fractional prices.
The defect affects the new lifecycle collaborator, not existing target-only
runs; native execution is still unavailable pending Task5B. No deployed or
merged behavior is implicated. Severity is moderate for the narrow boundary.

## Expected behavior and contract

The [approved lifecycle contract](../plans/native-stops.md#lifecycle-and-timing)
allows replacement equality. With 10 long units, observed close7.77 and an
AbsoluteStop(7.77) replacement, submission must succeed. The next opening
activates price7.77. The comparison must use the observed close without widening
trigger/validation tolerances.

## Reproduction

Environment: macOS worktree, Poetry Python3.11.4, locked project dependencies.
Synthetic ledger, initial capital10000, zero transaction costs; no provider or
file data needed. The tracked reproduction is
`tests/test_stop_lifecycle.py::test_replacement_equality_uses_exact_close_not_reconstructed_mark`.

```sh
poetry run pytest tests/test_stop_lifecycle.py -q --tb=short
```

The test fills10 units at7.77, records a close-issued stop-only AbsoluteStop(7.77),
submits against that same observed close, and checks next-open activation.

## Actual versus expected results

Before the fix, the command reported **1 failed, 67 passed**. Submission raised
`ValueError: replacement is beyond the completed close`.

Expected: accepted pending protection and next-open active price7.77.
Observed reconstructed value: `10 * 7.77 / 10 == 7.769999999999999`, below7.77.

## Evidence and cause

Verified cause: `submit` derived close using
`state.marked_value / state.quantity`. Multiplication/division roundoff changed
the strict replacement boundary. The tracked regression fails at submission,
without any native trigger implementation or numerical tolerance in the test.

## Suggested resolution

Pass the exact completed-bar close to the internal lifecycle submission method
as keyword-only `close_price`, validate it with the existing positive-price
contract, and compare directly. Keep the public callback and TradingState
signature unchanged. Do not broaden comparisons with a funding tolerance.

## Regression criteria

- [x] A long10 position at observed close7.77 accepts AbsoluteStop(7.77).
- [x] Next-open activation retains exact price7.77.
- [x] Strictly crossed replacements still reject for both sides; gap-valid
  replacements and the other lifecycle tests remain passing.

## Resolution and verification

- Fix reference: Published, verified Task5A commit
  `1595c053cb869a28b78a0dc1f2d2b6fbb46387d1`, changing
  `StopLifecycle.submit` and its callers to use the exact close.
- Regression test: The named test above is included in that published commit.
- Checks performed: Same lifecycle command after the fix: **68 passed**;
  `poetry run pytest -q`: **801 passed**. The owner's 2026-12-15 clarification
  confirms verified publication of that fix; this report does not claim a new
  independent repetition of its historical controller gates.
- Remaining limitations: Native stop triggers/fills belong to Task5B.
- Availability: Published Task5A predecessor commit above; no merge or release
  claimed. Native execution is separate Task5B work.

## History

- 2026-12-15: Reproduced during Task5A self-review, fixed locally with an exact
  observed-price input, verified the regression, and retained in-progress status
  until controller publication supplies an immutable fix reference.
- 2026-12-15: Marked resolved using the owner-confirmed verified published
  Task5A commit and its existing regression/801-test evidence.
