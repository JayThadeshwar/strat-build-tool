# BUG-0021: Affordable targets and flat exits rejected after short losses

| Field | Value |
| --- | --- |
| ID | BUG-0021 |
| Status | resolved |
| Severity | high |
| Discovered | 2026-12-15 |
| Updated | 2026-12-15 |
| Component | event_execution._target_delta; trading_ledger flat settlement |
| Tested revision | 72e6b1c79f859174b146c9948f5101abfb7f510b plus uncommitted Task3 implementation and regression tests |
| Affected revisions | Uncommitted Task3 implementation; predecessor has no event loop |
| Discovery source | Controller-supplied independent review: event_execution.py:_target_delta:affordable-cash-target |
| Related work | Issue #6 Task3; BUG-0020 is a separate exact-flattening defect |

## Summary and impact

An affordable signed cash target can fail after marking a fractional short
position. Strict floating-point funding comparison treats arithmetic residue as
insufficient equity, failing the whole configuration instead of executing its
target. High severity reflects blocked valid event runs at the funding boundary.
Follow-up review also reproduced fully funded zero-equity exits failing for
both `CashTarget(0)` and `ExposureTarget(0)`, first in sizing and then in ledger
settlement when exercised directly.

## Expected behavior and contract

The [canonical plan](../plans/event-driven-execution.md#loop-chronology) requires
cash targets to retain their requested notional and execute when funded after
fees. Genuine insufficient funding must reject without clipping or borrowing.

## Reproduction

macOS, Python 3.11.4, pandas 2.3.3. Offline normalized opens/closes
`[7.77, 7.77, 15.54]`, daily labels January 1–3, 2024, capital 1000, zero fees,
ON_DECISION. Decisions are `CashTarget(-500)` then `CashTarget(500)`; the test
also covers a repeated `CashTarget(-500)` that reduces the short at doubled price.

```sh
poetry run pytest tests/test_event_execution.py -q -k 'cash_target_affordable_after_short_loss_roundoff or cash_target_rejects_real_shortfall_after_short_loss or cash_target_funding_has_no_absolute_tolerance_floor'
```

## Actual versus expected results

The 500 short loses 500 when price doubles, so equity is mathematically 500.
Before the fix both signed target cases raised `Cash target exceeds post-fee
equity`, because marked equity was `499.9999999999999`. Expected successful
allocation of exactly the requested signed notional, ending equity 500 within
floating-point precision, zero fees, and a linked close/open journal for the
positive-target reversal.

Follow-up reproduction uses the same prices, capital 515, fees 100 bps,
`CashTarget(-500)` then either zero target. Exact arithmetic is entry fee 5,
short loss 500, exit fee 10, ending flat with zero equity. Before the follow-up
fix, sizing rejected available equity `-1.1546319456101628e-13`; direct ledger
closing produced the same negative cash and rejected settlement. Scaling all
currency amounts by 1e-12 also failed, with cash `-2.4233807008389483e-25`.

```sh
poetry run pytest tests/test_event_execution.py tests/test_trading_ledger.py -q -k 'fully_funded_zero_equity_exit or zero_equity_exit_rejects_genuine_deficit or close_settlement_cancellation_boundary'
```

## Evidence and cause

Verified in `event_execution.py`: cash funding used a strict greater-than
comparison. The existing exposure solution and legacy fixed-cash allocator
already tolerate relative 1e-12 numerical residue, with zero absolute tolerance.
That relative comparison fixes nonzero funding boundaries but cannot compare
a cancellation residual to zero. The follow-up verifies that flat settlement
also needs cancellation handling; ordinary marks and nonflat fills remain strict.

## Suggested resolution

Use the existing relative 1e-12, zero-absolute-tolerance convention in the cash
funding comparison. Leave quantity calculation and actual ledger fees unchanged.
Reject nonfinite funding, real shortfalls and underfunded tiny accounts.
For zero targets and flat ledger portions, reuse `_closing_cash` in the ledger:
normalize only negative cash within four times the largest operand ULP to zero.
The operands are cash, signed traded notional and fee, so the bound scales with
the actual arithmetic and has no fixed currency floor. Positive residual cash,
fill quantities, requested notionals, gross P&L and charged fees are unchanged.

## Regression criteria

- [x] Both signed 500 targets execute after the independently calculated 500
  short loss; reversal portions remain linked and fees stay zero.
- [x] Both signs reject requested magnitude 500.00000001 with only 500 equity,
  leaving the prior holdings intact and recording rejection without a new fill.
- [x] Capital 1e-12 rejects a 2e-12 cash target; no absolute rounding subsidy.
- [x] Existing fee-funding and exact-no-op tests remain passing.
- [x] Both zero-target types close the fully funded 515-capital example with
  exactly zero quantity, cash and equity; cumulative fees are 15 and loss 500
  within floating-point precision, with no extra fills on the next flat bar.
- [x] Independent ledger closing also settles to zero; genuine 1e-10 deficits
  reject atomically, and positive 1e-10 surplus is retained.
- [x] The exit tests cover both ordinary and 1e-12-scaled account amounts.

## Resolution and verification

- Fix reference: [6c1568d6e9eb2d215df131691291bab02c6e7ac9](https://github.com/JayThadeshwar/strat-build-tool/commit/6c1568d6e9eb2d215df131691291bab02c6e7ac9),
  containing `_target_delta` funding and shared ledger `_closing_cash` fixes.
- Regression tests: Both commands above name the initial and follow-up tests.
- Initial checks performed: Combined new-boundary run before the fix reported 10 failed,
  5 passed (two failures belong to this report); identical command after the
  fix reported 15 passed. The event execution/protection/ledger/interface suite
  then passed all 224 tests. Full command evidence is in the task handoff.
- Remaining limitations: Floating-point arithmetic remains in use. The funding
  comparison never changes the requested notional or charges extra fees.
- Availability: Merged into main at `c4e25d2` through PR #21, including the
  resolution documentation. [Post-merge CI](https://github.com/JayThadeshwar/strat-build-tool/actions/runs/49560409393)
  passed. This does not claim a packaged release.
- Follow-up TDD: The command above initially reported 6 failed, 8 passed:
  four engine cases failed funding and two direct ledger cases failed settlement.
  After the fix it reports 14 passed. The new return assertion's initial
  relative tolerance exposed ordinary ratio-minus-one cancellation; its final
  two-binary64-epsilon absolute bound is documented inline. All prior assertions
  and the new exact-zero balance checks are retained. The event execution,
  protection, interface and ledger suite reports 238 passed.
- Follow-up quality: `poetry run python -m scripts.quality --json-output
  /tmp/event-zero-equity-quality.json` passed: 715 tests, Poetry lock check,
  Ruff lint/format, whitespace and Black (45 files). Pylint scored
  9.72334004024145 on 17 runtime files and 9.68659420289855 on all 45 Python
  files, with identical stock options and zero error/fatal diagnostics.
  The controller independently repeated the full gate with the same passing
  results and verified the candidate published as `6c1568d`. Fresh independent
  full-task review approved without findings before commit and push.

## History

- 2026-12-15: Review finding reproduced for both target signs, fixed locally and
  verified with funding boundaries; awaiting controller commit.
- 2026-12-15: Follow-up zero-equity exits reproduced in sizing and settlement;
  shared bounded cancellation handling verified for both targets and scales,
  including genuine-deficit rejection. Still awaiting controller publication.
- 2026-12-15: Marked resolved after full validation, independent review and
  verified publication of fix commit `6c1568d`, including the zero-equity fix.
