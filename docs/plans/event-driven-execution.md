# Event-driven execution: approved issue #6 tasks 1–3

Status: Tasks 1–3 are implemented and merged; original Task 4 is also complete,
as recorded below. The original Ralph implementation was approved on 2026-12-15.
This replaces the exploratory phased draft. User decisions supersede the issue's
pseudocode. Native stop submission/trigger rules, the worked stop strategy and
full robustness assessment remain subsequent work.

## Completion record

Implementation is merged into main at
[`c4e25d2`](https://github.com/JayThadeshwar/strat-build-tool/commit/c4e25d29d34df5ee7b969cd0d4aac4d26be6ba30).
Original issue #6 Tasks 1–3 are complete. The owner also confirmed Task 4's
original basic transaction-cost scope complete: the ledger (`72e6b1c`) and
event loop (`6c1568d`) already implement it as necessary execution behavior.

Task 4 calculates actual target-to-quantity changes, charges
`abs(traded quantity) * fill price * transaction_cost_bps / 10000`, updates
cash/positions, and journals each fill. Entries, exits, reductions, reversals
and actual rebalancing incur their fees exactly once; no-op fills cost nothing.
Sizing accounts for fees and rejects genuine funding deficits. The existing
ledger and execution loop satisfy the original transaction-cost requirements.

Regression evidence includes
`test_full_fraction_accounts_for_entry_fee_once`,
`test_percentage_drift_sizes_against_post_fee_equity`, and ledger tests for
reversal fee allocation and zero-quantity no-ops. At the merged revision, all
715 tests and the full local quality gate passed; runtime/all-files Pylint
scored 9.72334004024145 / 9.68659420289855 with zero error/fatal diagnostics.
[Post-merge CI](https://github.com/JayThadeshwar/strat-build-tool/actions/runs/49560409393)
also passed. Required independent review approved the implementation before
publication. BUG-0019–0021 are resolved with immutable fix references.

The original Task 7 routing goal is implemented using explicit enums instead of
auto-detection, as agreed. Tasks 5–6 and robustness assessment remain pending.
Advanced cost models (fixed/minimum/tiered commissions, spread, slippage,
liquidity, partial fills, market impact and financing) are separate future scope,
not unfinished acceptance criteria for Task 4.

## Delivery and branch stack

Execute [event-queue.json](../tasks/event-queue.json) in order:
1. [Interfaces](../tasks/event-strategy-interface.md).
2. [State and audit ledger](../tasks/event-trading-state.md).
3. [Event loop](../tasks/event-execution-loop.md).

User explicitly authorized dependent branches without waiting for merges.
First base: feat-frequency-aware-metrics at verified published commit
3388d01edba716f3254aeae3a1b5f439d0560670, containing OHLCV and frequency metrics.
Task2 starts at Task1's verified published commit; Task3 starts at Task2's.
Each gets a fresh session/branch. Preserve unrelated root plans and completed
.ralph/library-run evidence. Exact bases and predecessor PR branches must appear
in final handoffs; don't imply merges or CI runs that haven't occurred.

Stock Ralph waits for default-branch ancestry. This queue may use a local
operator adapter overriding ONLY branch preparation to verify/pin the approved
stack and copy these documents. Preserve all task budgets, integrity checks,
isolation, gates, independent reviews, commit/push and reporting. No tracked
Ralph changes, manually rewritten counters or reuse of exhausted budgets.

## Interfaces and units

Preserve the flat module layout; earlier package imports were illustrative.
Search existing helpers and choose focused owning modules without packaging work.

- ExecutionMode.VECTORIZED and ExecutionMode.ON_BAR explicitly select routing.
  Existing calls default to vectorized. Require enums in public Python options;
  serialize values as strings. Unknown/wrong route errors are explicit.
- Existing TradingStrategy remains usable unchanged. VectorizedStrategy may
  alias it. EventDrivenStrategy is independent: no generate_signals requirement,
  full-frame load_data inheritance or automatic override detection.
- on_bar(bar: OHLCVBar, state: TradingState) returns frozen
  StrategyDecision(target=ExposureTarget(fraction=0.5)),
  StrategyDecision(target=CashTarget(amount=50000)), or None.
- Targets describe TOTAL signed desired positions, not incremental purchases.
  Exposure fraction is in [-1,1]; cash amount is account-currency notional.
  Negative means short; zero requests flat. Reject booleans, NaN/infinity and
  wrong types. Cash affordability is checked when executing. No legacy stake
  multiplier and no reinterpretation of target units via exposure_mode.
- RebalancePolicy.EVERY_BAR is default: maintain the active target at each
  eligible opening. ON_DECISION rebalances only after an explicit decision,
  including a repeated target. None does not cancel a persistent instruction.
  Until the first target the account remains flat.
- StopConflictPolicy.STOP_FIRST is default; TARGET_FIRST is the alternative.
  These govern OPENING conflicts, never future intrabar prices.
- Keep event settings separate from legacy allocation settings. Reuse validated
  common capital/fee/annualization configuration where suitable. Document legacy
  stake/exposure_mode as vectorized sizing settings, unused for event targets.
  Event configuration owns rebalance and stop-conflict policy.

Public event APIs expose delivered completed bars and optional immutable past
history, never future rows or an engine/Backtester reference. External feature
causality remains the user's responsibility; this is not an execution sandbox.
Avoid copying the entire accumulated history into every state snapshot.

## State, accounting and audit

One net position per instrument, signed fractional quantity, weighted-average
entry price. Single instrument/account currency research model only. Instrument
metadata does not enable futures multipliers, margin, borrow availability or FX.
Fractional units avoid incidental exchange-lot rules; disclose these assumptions.

Immutable TradingState snapshots expose completed-bar label, instrument, cash,
equity, quantity, marked value, actual exposure, entry price (None when flat),
gross realized price P&L, unrealized P&L, cumulative fees, active target/policy
and pending/protection context where applicable. Frozen nested values are
required. Mutable accounting stays engine-owned.

At mark P: equity = cash + quantity * P.
Also: equity = initial capital + gross realized P&L + unrealized P&L - fees.
Fees debit cash exactly once, separately from entry basis. Increasing weights
entry by absolute quantities; reducing retains entry and realizes P&L against it.
Flattening clears entry. Reversal closes the old side and opens the remainder
at the fill price. Link reversal portions and allocate actual fees without
double charging. Zero quantity changes produce neither fills nor fees.
Short sales credit proceeds; signed liabilities remain in equity. This is not
a production short-borrow/margin model.

Always retain immutable ordered decisions, fills, accounting and engine actions
in a separate journal. Include deterministic sequence/IDs, parent decision/target,
bar label plus execution phase, signed quantity, price, fee, reason, and
cash/quantity/entry before and after. Rebalances reference their active target;
cancellations, rejections and final unfilled decisions have explicit records.
Do not fabricate an exchange-open timestamp from a date-only bar label.
Identical runs produce identical economic journal IDs/records. Run-level
wall-clock acquisition metadata may differ. Earlier snapshots never change.

## Loop chronology

Engine owns normalized data and consumes existing iter_bars. Reuse acquisition,
normalization, metadata, snapshot hashing and frequency-aware metrics.
Preserve legacy loader minimum/validation; low-level engine tests can use short
normalized frames. Event route requires finite positive opens/closes and
strictly increasing unique timestamps. Ordinary market targets do not require
high, low or volume. Never synthesize missing OHL.

For each bar:
1. Mark old holdings at the open before sizing: existing holdings earn the gap;
   a new entry cannot earn the preceding close-to-open move.
2. Resolve opening protection versus pending/automatic target using the selected
   conflict policy and ONLY opening information.
3. Apply eligible target changes, recording actual fills/fees/accounting.
4. Invoke the intrabar-protection seam on resulting holdings.
5. Mark at close, append equity observation and reconcile.
6. Deliver completed bar and immutable state to on_bar. Validate and queue any
   new decision for the NEXT open.

First row is initial capital and zero return/exposure; no decision precedes
its callback. Do not insert a duplicate initial timestamp or change existing
metric conventions. End holdings are marked at final close, not liquidated;
final decisions are unfilled and journaled. Isolate state per run/configuration.
A callback failure must not become partial success for that configuration.

Minimal per-fill proportional fees are necessary for this usable increment.
fee = abs(traded quantity) * opening fill price * transaction_cost_bps / 10000.
No additional slippage, partial fills, liquidity, borrow costs, interest or tax.

Routine sizing convention: ExposureTarget uses POST-TRANSACTION-FEE equity.
Solve the fee/size relation so a 100% target remains feasible with costs instead
of borrowing the fee. CashTarget retains exact notional and must fit post-fee
equity: fail explicitly when unfunded, without clipping or borrowing.
At execution, bound gross desired notional by available equity. Drift may exceed
target exposure between rebalances; this is not maintenance-margin simulation.
Reject nonfinite/negative equity clearly; never open exposure at zero equity,
and avoid division by zero when safely flat. Document and test funding edges.

## Protection boundary

Native stop submission/replacement/activation and gap/range pricing belong to
Task5. Do not expose a misleading partially supported stop payload or claim
native stop support. Task3 provides deterministic INTERNAL protection hooks
(no-op by default) and tests them with a controlled fake collaborator.

For an existing opening protection event:
- STOP_FIRST executes protection first, cancels active/conflicting pending
  targets and prevents automatic re-entry.
- TARGET_FIRST applies the eligible target first, then evaluates protection on
  resulting holdings. Closing/reversing invalidates old-side protection; an old
  long stop must never become a short stop.
- Any stop exit clears the active target. A fresh close decision can enter only
  next bar. Later intrabar events never retrospectively cancel opening fills.

Record policy, ordering and cancellation reasons. Do not introduce a public
plugin system just to create this seam. Native stop tests come with Task5.

## Compatibility and scope boundaries

Preserve vectorized numerical behavior, custom loaders, snapshots, columns,
metrics and existing callers. A fill ledger is not allocate_portfolio's return
model: reuse domain helpers only when contracts match, never duplicate formulas
or silently route ledger quantities through return allocation.

Reuse metric_math for equity-based metrics and frequency settings. Mark event
portfolio engine/policies explicitly; don't invent legacy unit-return columns.
Reject compare_stakes reconstruction for event-ledger portfolios until a real
strategy-rerun API exists. Reject optional avg_trade_return for event results
because its current meaning is legacy position-change statistics, not realized
trade P&L. Preserve other defined metrics and legacy optional metric behavior.

Task3 includes minimum explicit Backtester.run_backtest dispatch so the engine
is usable. This supersedes issue Task7 auto-detection. Expose per-run portfolios
and immutable journals through a documented nonbreaking result/accessor rather
than hiding audited execution behind a metrics-only grid result.

Excluded: native stops/take profits/trailing, intrabar sensitivity runner,
robustness CLI, separate lots, live/multiasset/FX/margin execution, corporate
action cash flows, packaging/dependency/tooling changes, resampling/calendars,
unrelated fixes and the production example strategy.

## Independent acceptance evidence

Expected outcomes must not call production helpers.

- Ledger, initial3000, no fees: buy10@100 then10@120 => average110.
  Sell5@130 => realized100, quantity15, entry110. At130 unrealized300, equity3400.
- Initial1000, no fees: first close100 emits ExposureTarget(0.5); next open105,
  close110 => quantity100/21, cash500, equity1023.809523809524.
- Initial1000, price100, 10bps: ExposureTarget(1) => notional999.000999000999,
  fee0.999000999001, cash0, equity999.000999000999. CashTarget(1000) fails.
- Initial1000, no fees, CashTarget(500), opens/closes[100,100,200], decisions
  [target,None,None]: EVERY_BAR quantity[0,5,2.5], cash[1000,500,1000];
  ON_DECISION quantity[0,5,5], cash[1000,500,500]. Final equity1500 for both.
- Explicit repeated targets under ON_DECISION rebalance; None does not.
  Cover proportional drift, negative targets, reductions/reversals/fees,
  unfunded targets, zero-equity/nonfinite boundaries and exact no-op fills.
- Future-data perturbation cannot change earlier states/decisions. Snapshot,
  strategy and journal mutation cannot affect later callbacks/other runs.
- Fake opening stop+pending increase distinguishes conflict policies. A later
  intrabar fake stop follows the already-recorded opening fill.
- Existing regressions pass unchanged; mixed grids retain valid results and
  accurate failure counts, acquisition occurs once and input hash is stable.

## Workflow and handoff

TDD, complete shared quality gate, Black, both Pylint scopes strictly >9.5 with
zero E/F, and fresh ephemeral read-only review are required for every task.
Never delete/skip/weaken assertions. Persist significant defects and bug-index
entries even if fixed. Record actual commands/counts/scores, exact base/commit,
limitations and copy-ready PR description. Do not equate local checks with CI.
