# BUG-0023: Native execution rejection points to an unrelated decision

| Field | Value |
| --- | --- |
| ID | BUG-0023 |
| Status | resolved |
| Severity | moderate |
| Discovered | 2026-12-15 |
| Updated | 2026-12-16 |
| Component | EventEngine native stop rejection audit |
| Tested revision | 1595c053cb869a28b78a0dc1f2d2b6fbb46387d1 plus uncommitted Task5B lifecycle integration in event_execution.py |
| Affected revisions | Local Task5B integration before operation-specific rejection recording, including the initial rejection-preservation fix; published predecessor rejects native commands and is not claimed affected |
| Discovery source | Native execution acceptance tests and independent review finding event_execution.py:EventEngine.run:rejection-origin |
| Related work | [Issue #6 Task5B](../tasks/native-stop-execution.md), [native-stop plan](../plans/native-stops.md) |

## Summary and impact

An invalid stop-only replacement generated a correct lifecycle rejection, then
an additional engine rejection whose parent was the original target decision.
The final audit record therefore misidentified the failed instruction, although
cash, holdings and old protection remained intact. This is a moderate audit
contract defect; consumers using only the final rejection received the wrong
cause. It was reproduced in both directions on synthetic data, not a live system.

Independent review then found the inverse provenance failure in the generic
handler: with active protection, an unfunded target's rejection linked to the
earlier stop decision. Preserving lifecycle rejections alone did not fix this
case. Funding correctly rejected the target; the recorded cause was incorrect.

The second independent review found a remaining stop-exit case: pending
reversal protection overrides the origin of the existing stop whose exit fails.
The queue stopped on the repeated audit-provenance blocker. After explicit owner
authorization, the exact case was reproduced and fixed locally at the stop-exit
operation. The final quality gate and fresh independent review passed; the fix
is published in commit b05bcec929086da0c71571341f1ac9bd852f4bd2.

## Expected behavior and contract

The [canonical plan](../plans/native-stops.md#decision-and-snapshot-api) requires
rejections to identify their originating decision. Once the lifecycle records
a rejection, the engine must propagate the exception without adding a conflicting
record pointing to a previously accepted target.
Target sizing/fill failures must identify the target being executed, while a
stop-exit funding failure must retain the stop's originating decision.

## Reproduction

Python 3.11.4, pandas 2.3.3, Poetry environment on macOS. Use capital 10000,
zero fees and flat OHLC at 100. At the first close submit a 1000 cash long target
with absolute stop 90. At the next close submit only AbsoluteStop(101). Mirror with
cash target -1000, old stop 110 and replacement 99 for the short case.

The tracked deterministic reproduction is:

```sh
poetry run pytest tests/test_native_stops.py -q --tb=short
```

`test_invalid_existing_replacement_keeps_old_stop_and_linked_rejection` checks
both directions. Before the fix its parent-decision assertion failed twice.

For the review finding, use capital 1000, zero fees, ON_DECISION, and three
OHLC bars at 100. Submit `StrategyDecision(CashTarget(500), AbsoluteStop(95))`,
then `StrategyDecision(CashTarget(2000))`. The regression
`test_target_funding_rejection_references_target_with_active_stop` also mirrors
short targets -500/-2000 with stop 105 and exercises both conflict policies.
The same native-suite command reproduced four wrong-parent assertion failures
with 79 tests passing before the operation-specific fix.

The second reviewer independently reproduced the remaining case with capital
1000, transaction costs10000bps, STOP_FIRST and ON_DECISION. Use valid OHLC
rows with each row's open/high/low/close uniformly100,100,130. First submit
`StrategyDecision(CashTarget(-400), AbsoluteStop(105))`; at the next close
submit `StrategyDecision(CashTarget(100), AbsoluteStop(90))`. The old short stop
triggers at the third opening before the pending reversal can execute.
Its exit fails because equity480 cannot pay the520 exit fee. Expected rejection
origin: the triggered short decision, record2. Observed: the pending long
decision, record9. The operator initially persisted this as unresolved review
evidence. The authorized follow-up now tracks the exact case in
`test_failed_stop_exit_with_pending_reversal_uses_triggering_decision` and
observed its wrong-parent failure before changing the implementation.

## Actual versus expected results

Expected: the final REJECTION links to `StrategyDecision(stop=AbsoluteStop(101))`
(or short replacement 99) and retains old stop 90 (or 110).

Observed: the final record linked to
`StrategyDecision(CashTarget(1000), AbsoluteStop(90))` (or the original short
entry), following an earlier correctly linked lifecycle rejection. Only the
initial 10-unit fill existed; economic state was not changed by the rejection.

Review reproduction expected: the final rejection references the 2000-target
decision, with only the initial 5-unit fill at 100, cash 500, equity 1000 and
zero fees. Observed: it referenced the original 500-target/95-stop decision.
The short mirror retained -5 units and cash 1500, with the same provenance error.

Second-review reproduction: expected parent 2, observed parent 9. Before and
after the provenance fix, the only fill is -4 units at 100 with fee 400. Retained
cash is 1000, quantity -4, average entry 100, gross realized P&L 0 and cumulative
fees 400. Marking at 130 gives equity 480. The rejected exit creates no fill and
does not debit its unaffordable 520 fee; old stop 105 and pending reversal
target/protection remain in the failed-run context.

## Evidence and cause

`StopLifecycle.submit` rejects beyond-close replacements through `_reject`,
which journals the submitting decision before raising. `EventEngine.run` then
caught that exception and appended its generic rejection, deriving the parent
from the active target. The stop-only decision had not replaced that target.
The extra rejection and wrong final parent were directly observed by the tests.

The generic handler also unconditionally selected a pending/active stop origin
over the target origin. That override incorrectly attributed `_target_delta`
funding errors to the stop. Recording sizing/fill rejection inside `_rebalance`
identifies the failed operation before the generic handler runs. Existing
lifecycle entry-guard rejections remain authoritative and are not duplicated.

The second review identifies the remaining override at `EventEngine.run`
lines450–452. Tested candidate: predecessor1595c053cb869a28b78a0dc1f2d2b6fbb46387d1
plus uncommitted Task5B changes; `event_execution.py` SHA-256
`27fec29ff70c69d557688397dbc50fa98259049d358d10b78f5213cacd60206b`.
The independent review explicitly reports the additional reproduction and
157 passing focused tests; it did not independently repeat the full gate.

The authorized follow-up records ledger fill failures inside `EventEngine._exit`
with the captured active stop's decision ID, through the existing `_record`
method. The outer handler preserves this operation-local rejection and re-raises
the original exception. Trigger records still reference the stop's creation;
successful fills still reference the trigger. No ledger/funding rule changes.

## Suggested resolution

Preserve an already-recorded rejection for the same timestamp and phase, and
re-raise the original exception. Record target sizing/fill failures using the
executed target's decision through the existing engine/ledger audit mechanism.
Keep stop-related failure provenance and genuine-deficit rejection unchanged.
For the reversal case, record stop-exit funding failures at their
source with the actual triggering stop rather than inferring the parent from
pending protection. This is implemented in the published fix with the regression
above.

## Regression criteria

- [x] Invalid long/short replacements retain the original stop and only one fill.
- [x] The final rejection references the rejected stop-only decision.
- [x] Target-only and fake-hook regression assertions remain intact.
- [x] Long/short unfunded targets reference the rejected target under both
  conflict policies, without extra fills, fees or duplicate rejections.
- [x] Unaffordable stop exits reference their separate stop-only decision under
  both conflict policies; 480 equity cannot pay a 520 exit fee.
- [x] An unaffordable old-side stop exit with pending reversal protection
  references the actual triggered stop, not the pending opposite-side decision.
- [x] Opening replacement and intrabar stop-exit failures keep the triggering
  stop's origin under both conflict policies, without extra fills or fees.
- [x] A target executed first, or after an effective stop cancellation, owns
  its funding failure; no stop trigger is recorded for that failed target.

## Resolution and verification

- Fix reference: [b05bcec929086da0c71571341f1ac9bd852f4bd2](https://github.com/JayThadeshwar/strat-build-tool/commit/b05bcec929086da0c71571341f1ac9bd852f4bd2),
  published on feat-native-stop-execution in [PR #24](https://github.com/JayThadeshwar/strat-build-tool/pull/24).
- Regression tests: Invalid replacement, target-funding origin and stop-exit
  origin cases named above in `tests/test_native_stops.py`.
- Checks performed: The native suite had two wrong-parent failures before the
  fix; all 67 then-current native cases passed afterward. The expanded seven-file
  execution/ledger suite passed 408 tests, and full `poetry run pytest -q
  --tb=short` passed 885 tests. After additional automatic-reduction coverage,
  the final full suite passed 889 tests.
- Review-follow-up TDD: `poetry run pytest tests/test_native_stops.py -q
  --tb=short` reported **4 failed, 79 passed** before the fix, all four failures
  comparing the rejected target with the unrelated stop decision. The same
  command passed **83 tests** after operation-specific rejection recording.
  Two added stop-exit provenance cases already passed before the fix. An initial
  test draft also used an unavailable AccountBalance.equity attribute; its
  assertions were corrected to cash plus marked quantity before the red run.
- Review-follow-up full regression: `poetry run pytest -q --tb=short` passed
  **895 tests**, including native stops/grids, lifecycle, target-only, fake hooks,
  ledger, snapshot and frequency regressions.
- After formatting, the seven-file execution/ledger suite passed **418 tests**;
  changed-file Ruff lint/format and Black compatibility checks passed.
- Final controller evidence before the second review: all shared quality gates
  passed, with **895 tests**, runtime Pylint9.685144124168515 and full Python
  Pylint9.669168325930464. Both scopes had zero error/fatal diagnostics.
- Historical review rejection: the second fresh independent review rejected the candidate
  for the pending-reversal stop-exit origin above. Ralph stopped after two
  normal attempts under its repeated-blocker policy; no final approval existed
  at that stage.
  The operator then added this unresolved review evidence to the report only;
  those additions were inspected before this authorized implementation follow-up.
- Second-review follow-up red: `poetry run pytest
  tests/test_native_stops.py::test_failed_stop_exit_with_pending_reversal_uses_triggering_decision
  -q --tb=short` reported **1 failed**, specifically `assert 9 == 2`. All
  independent account/fee/context assertions preceding that comparison passed.
  With nine additional opening/intrabar/target/cancellation cases,
  `poetry run pytest tests/test_native_stops.py -q --tb=short` reported
  **1 failed, 92 passed** before the source fix.
- Second-review follow-up green: the same native-suite command passed
  **93 tests** after recording stop-exit failures at their source. The earlier
  long/short target-funding regressions remain unchanged and pass.
- Second-review follow-up full regression: `poetry run pytest -q --tb=short`
  passed **905 tests**. Changed-file Ruff lint/format and Black compatibility
  checks passed; `git diff --check` passed.
- Final controller verification for published commit b05bcec: full shared quality
  gate passed with **905 tests**, runtime Pylint **9.685840707964601** and full
  Python Pylint **9.673536933955168**, with zero error/fatal diagnostics.
  Fresh independent review of the full Task5B diff approved with no findings.
- [Remote Quality CI](https://github.com/JayThadeshwar/strat-build-tool/actions/runs/49604607538)
  passed on that published revision.
- Availability: Fixed and verified on the published PR branch. PR #24 remains
  unmerged as of this resolution update; no release is claimed.

## History

- 2026-12-15: Reproduced while integrating native stops, added both regressions,
  implemented rejection preservation, and verified local tests. Status remains
  in-progress until an immutable fix reference is available.
- 2026-12-15: Independent review found unfunded targets linked to an unrelated
  stop. Reproduced both directions/policies, added distinct stop-exit provenance
  coverage and recorded target-operation failures at their source. Local native
  tests pass; final controller verification and immutable fix reference pending.
- 2026-12-15: Second independent review reproduced wrong stop-exit provenance
  with a pending reversal. Operator persisted the unresolved reproduction after
  the stock repeated-blocker stop; no code fix, resume or publication followed.
- 2026-12-15: Owner authorized the source repair. Reproduced parent 9 versus 2,
  recorded stop-exit failures with the triggering stop's decision, and verified
  the native regressions. Controller verification/review/publication remain pending.

- 2026-12-16: Recorded the published fix reference, final 905-test quality gate,
  independent review and successful remote CI. Marked the report and index
  resolved on that revision; retained the earlier reproduction and repair history.
