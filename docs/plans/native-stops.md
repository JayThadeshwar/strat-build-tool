# Native protective stops: issue #6 Task 5

Status: approved for implementation through Ralph on 2026-12-15. The owner
explicitly authorized the sequential queue and publication on stacked branches.
Replacement activation followed by an opening exit on a gap is approved.
Tasks 1–4 and explicit enum routing are already implemented; see the
[execution completion record](event-driven-execution.md#completion-record).

Implement through two dependent increments:

1. [5A: instructions and lifecycle](../tasks/native-stop-lifecycle.md).
2. [5B: native execution](../tasks/native-stop-execution.md).

The [approved queue](../tasks/native-stops-queue.json) runs 5A, then 5B, then
[Task6: worked strategy](mean-reversion-stop-strategy.md), without waiting for
merges. Each task uses a fresh worker and isolated branch/worktree, based on the
verified published predecessor; 5A starts from refreshed main. A local adapter
changes preparation only; stock Ralph retains attempts, budgets, quality,
independent review, commit and push ownership. The operator creates a
ready-for-review PR after each successful publication, using the repository
template and the preceding branch as the dependent PR base. Never auto-merge.

Keep the one-hour task budget, five implementation attempts, three additional
Black/Pylint-only repair attempts and repeated-blocker stop rule. Save progress
and report a genuine stop; AFK authorization does not waive gates or limits.

## Agreed policies

| Concern | Contract |
| --- | --- |
| Stop representation | Distinct immutable AbsoluteStop(price) and EntryRelativeStop(distance) types. Distance is a fraction: 0.05 means 5%. |
| Initial activation | StopActivationPolicy.AFTER_FILL is default; NEXT_BAR is also supported. |
| Same-side additions | StopRebasePolicy.KEEP_PRICE is default; RECALCULATE_ON_ADDITION is also supported for entry-relative stops. |
| Protected quantity | The entire current net position, including added units; never individual entry lots. |
| Partial reduction | Keep the stop price and protect the remaining quantity. |
| Close or reversal | Cancel old-side protection; the opposite position needs its own explicit protection. |
| New immediately protected entry with already-triggered absolute stop | Reject before any fill or fee and fail that configuration with an audited reason. Do not offer the enter-then-exit alternative in this increment. |
| Replacement crossed by the next opening gap | Activate the replacement and exit the existing position at the opening price. Do not reject a previously valid replacement because of that gap. |
| Opening stop/target conflict | Preserve existing STOP_FIRST default and selectable TARGET_FIRST. |
| Stop exit | Clear active/pending targets so automatic rebalancing cannot reopen. A fresh close decision may request entry at the next open. |

An entry-relative stop resolves from the actual initial fill: for fill P and
distance d, long stop P*(1-d), short stop P*(1+d). Validate finite positive
absolute prices, nonboolean finite distances strictly between zero and one,
and supported typed policy values. These initial limits keep long stop prices
positive and apply consistently to both directions.

Expose both new policy enums through EventConfig and keyword-only
Backtester.run_backtest options. Preserve current defaults and existing callers.
Record their enum values in run/snapshot metadata, using the existing metadata
owner; verify JSON serialization and per-grid configuration isolation.

## Decision and snapshot API

Extend the existing immutable StrategyDecision backward compatibly. Proposed
shape: optional target plus an optional typed stop command. Existing
StrategyDecision(ExposureTarget(...)) and CashTarget calls remain valid.

- Omitted stop command means keep existing protection, not cancel it.
- AbsoluteStop or EntryRelativeStop requests creation/replacement.
- A distinct immutable CancelStop command requests cancellation.
- A stop-only decision must not resize or resubmit the active target. Existing
  EVERY_BAR rebalancing still operates independently under its configured rule.
- Callback None retains current instructions. An empty StrategyDecision with
  neither a target nor a stop action is rejected to catch accidental no-ops.
- One stop per net position. Stop-only creation/replacement while flat with no
  entry to protect is invalid. Cancelling absent protection is an audited no-op.
- A zero target closes the position and cancels protection. Reject a combined
  zero target plus new stop rather than silently discarding contradictory intent.

Expose immutable active/scheduled stop snapshots through TradingState context:
identity, specification, resolved price, protected side, originating decision,
activation phase and status. Preserve existing context fields and callers;
append defaulted fields where necessary. Do not expose mutable lifecycle state.

Use existing audit/journal owners. Record creation, scheduling, activation,
replacement, rebase, cancellation, trigger and rejection, with originating
decision/stop IDs, bar label plus phase, and before/after stop values. Existing
fill records remain the source for quantities/prices/fees; do not duplicate
accounting. Journal references must remain deterministic across equivalent runs.

## Lifecycle and timing

Close-issued updates take effect at the NEXT open. Existing protection remains
in force until an accepted replacement/cancellation becomes effective; changing
a returned object cannot alter a completed bar or an earlier snapshot.

Attached protection for a new entry resolves only after its actual fill:

- AFTER_FILL activates immediately after that fill and may trigger later within
  the same bar. The entry guard checks an absolute stop before committing the
  entry: long open <= stop, or short open >= stop, is already triggered.
- NEXT_BAR stores the resolved stop inactive through the entry bar, then
  activates at the following available bar's open before eligible gap checks.
  A gap through that scheduled stop exits existing holdings at the open. This
  policy intentionally does not protect the entry bar.
- Closing/reversing before activation cancels the scheduled old-side stop.
- The initial-activation policy applies to attached new-entry stops. Explicit
  replacements on existing positions take effect atomically at the next open;
  NEXT_BAR must not add an extra bar of delay to those replacements.

An entry-relative replacement on existing holdings resolves from the current
weighted-average entry. After activation, KEEP_PRICE retains that resolved
number until an explicit replacement. RECALCULATE_ON_ADDITION recalculates from
the post-addition weighted-average entry whenever absolute same-side quantity
increases, including automatic rebalances. It may tighten or loosen protection.
An active stop's rebase is effective after that opening fill; a stop whose first
activation is still scheduled remains inactive until its scheduled open.
AbsoluteStop never rebases. No new fill means no automatic addition rebase.

Validate a replacement on an existing position using information available at
submission: a long absolute/resolved replacement above the completed close, or
a short replacement below it, is invalid. Equality is allowed and becomes an
eligible trigger at activation. A replacement valid when submitted remains
valid across an adverse next-open gap; it must trigger instead of being rejected.

## Opening ordering and native execution

Integrate with the existing event loop rather than creating a second executor.
Make replacement/cancellation effective on eligible existing protection at the
open, then apply the chosen conflict policy. A stop attached to a flat entry or
reversal belongs to the resulting new side and activates only after its fill;
never apply it to the old side. STOP_FIRST may cancel that pending target and
its attached instruction if old-side protection exits first. For an existing
same-side target plus replacement, the replacement becomes the eligible stop
at that open and conflict ordering determines whether target or exit goes first.

- STOP_FIRST: evaluate opening protection before the target/rebalance; a stop
  exit cancels conflicting targets and prevents automatic same-bar re-entry.
- TARGET_FIRST: apply the pending target/rebalance first, invalidate protection
  on a close/reversal, perform any eligible relative rebase, then evaluate
  protection on the resulting position. Any new entry still uses its entry guard.
- Intrabar checks occur after opening fills and activation. They cannot erase
  or retrospectively cancel a recorded opening transaction.

For a long stop S: open <= S exits at open; otherwise low <= S exits at S.
For a short stop S: open >= S exits at open; otherwise high >= S exits at S.
Touching counts; do not widen trigger comparisons with funding tolerances.
An active stop that becomes triggered immediately by an opening rebase exits at
that opening price before evaluating later range values.

Charge the existing proportional fee on the actual entire-position exit and
reuse FillLedger and shared funding/settlement conventions. Preserve genuine
insufficient-funds/negative-equity failure behavior, including adverse gaps;
do not introduce borrowing, margin liquidation or silent size reduction.

Native intrabar protection requires finite positive OHLC with low <= high,
high >= max(open, close), and low <= min(open, close) on consumed protected bars.
Validate required data before applying fills for that bar. Ordinary event runs
without native protection retain their open/close-only contract; vectorized
validation is unchanged. Volume remains optional. Never fill missing highs/lows
from close or use invalid future rows to change earlier decisions.

No forced final liquidation. A final close-issued stop action is unexecuted and
reported, just like a final target. Final state/journal retain active or pending
protection truthfully. Each grid/scenario gets isolated lifecycle state.

## Independent acceptance matrix

Use zero fees unless a case explicitly specifies them; calculate expectations
independently of production sizing and ledger helpers.

| Case | Expected evidence |
| --- | --- |
| Long relative entry | Fill105, distance0.05 resolves99.75. AFTER_FILL with low98 exits at99.75 in that bar; NEXT_BAR does not. |
| Short relative entry | Fill100, distance0.05 resolves105; later high105 triggers an exit at105. |
| Existing long gap | Active stop95, next open90 exits the full net quantity at90, never95. Mirror the case for shorts. |
| Invalid new protected entry | Pending long AbsoluteStop95, entry open90, AFTER_FILL: no entry/exit fills or fees; explicit rejection and failed configuration. |
| Delayed activation gap | NEXT_BAR stop95 remains inactive in its entry bar; subsequent open90 activates and exits at90. |
| Replacement gap | Existing long20, old stop90, previous close100 requests95, next open92: replacement activates and all20 exit at92. |
| Keep price on addition | Buy10@100 with 5% stop95, add10@120: KEEP_PRICE stop95 protects all20. Touch95 exits all20. |
| Rebase on addition | Same fills under RECALCULATE_ON_ADDITION: average110, stop104.5 protects all20. AbsoluteStop95 remains95 under either policy. |
| Partial reduction | Reducing20 to10 retains the current resolved stop price and protects only the remaining10. |
| Cancellation | A close-issued CancelStop takes effect at next open, is journaled, and cannot undo an earlier bar's exit. |
| Stop-only update | Under ON_DECISION, a stop-only decision causes no target fill. Under EVERY_BAR it does not add a second rebalance. |
| Fees | Long20 exits at92 with10bps: fee1.84, charged once and linked to the stop. Same-bar entry/exit charges both actual transactions. |
| Conflict policies | Opening stop plus pending increase produces expected distinct fills/journal ordering for both existing enum values. |
| Close/reversal | Old active/scheduled stop is invalidated; a new-side attachment is independently resolved and never tested on old holdings. |
| Invalid data/failure | Missing/inconsistent required OHLC fails with audit evidence; no fabricated prices, hidden partial success or cross-grid state leak. |
| Causality/finality | Later data perturbations leave earlier states unchanged; old snapshots stay frozen; final actions remain unexecuted and reported. |

## Implementation boundaries and verification

5A supplies types, immutable snapshots and a testable engine-owned lifecycle.
Until 5B integrates execution, native commands must fail explicitly in the event
route rather than being silently ignored. Existing target-only callers remain
fully functional at both intermediate and final revisions.

5B replaces the production no-op protection behavior with native protection and
tests both policies using real stops. Preserve existing fake-hook ordering
coverage as useful isolation tests; do not delete/weaken assertions to pass.

Reuse existing scalar/config validators, target dispatch, ledger, journals,
snapshots, metrics and grid failure reporting. Update public documentation and
test goals when each capability actually lands. TDD, full quality gates and the
applicable independent implementation review remain required; report qualifying
defects with matching index entries even when fixed during the task.

Excluded: take-profit/bracket orders, trailing stops, per-entry lots, stop-limit
orders, liquidity/slippage/partial fills, financing/margin, live execution,
multiasset/FX, scenario runner and inferred intrabar paths. The initial fixed
stop model does not infer high-before-low order or claim finer data than OHLC.
Task6's worked strategy follows native stops. Broader intrabar uncertainty and
robustness assessment remain separate planned work.

## Task5A implementation record (local, 2026-12-15)

The existing plan was reused. Types and policy options, immutable submitted/
scheduled/active context, ledger-backed lifecycle audit and explicit engine
rejection are implemented locally. The controller still owns the full gate,
independent review, commit and push. Task5B/Task6 remain unimplemented.

Behavioral TDD evidence:

- `poetry run pytest tests/test_stop_lifecycle.py -q`: initially failed because
  StrategyDecision did not accept `stop=None`; target/ledger regressions then
  passed after adding the backward-compatible typed decision contract.
- The lifecycle suite then reported 27 failures against unimplemented transition
  methods (26 type/validation cases passed), followed by 53 passes after lifecycle
  implementation. Further tests cover reversal attachments, pending entries,
  invalidation, immutable timestamps and both directions.
- `poetry run pytest tests/test_event_execution.py tests/test_event_strategy.py
  -q --tb=short`: 7 failures demonstrated ignored combined native commands,
  wrong stop-only rejection, and missing run policy options; those cases pass
  after the explicit boundary rejection and metadata changes.
- [BUG-0022](../bugs/BUG-0022-stop-replacement-close-roundoff.md) documents a
  self-review boundary defect, its observed red result and local verified fix.
- Final `poetry run pytest -q`: **801 passed**. After test annotation/formatting
  cleanup, the five focused lifecycle/event/ledger files passed **324 tests**.
  Changed-file Ruff lint/format and Black compatibility checks passed. These
  checks do not substitute for the controller's full shared gate and review.

Searches of existing type/scalar validation, protection hooks, fill accounting,
context/journal and metadata call sites found no stop lifecycle implementation.
The new lifecycle module owns scheduling only; it reuses `_finite_real`, the
existing FillLedger accounting/average entry, audit records and frozen context.
No balances, fees, target sizing or snapshot export logic are duplicated.
ExecutionPhase moved to immutable contracts and remains available through its
original trading_ledger import path to avoid a circular dependency.

Issue #6 was rechecked through the GitHub connector (reauthentication required)
and public URL fetch (inaccessible). No current remote issue contents were
obtained; the owner-approved local plan remains the explicit specification.
