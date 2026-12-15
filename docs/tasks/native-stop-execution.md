# Issue #6 Task 5B: native protective stop execution

## Approved scope

The owner explicitly approved implementation through Ralph on 2026-12-15,
after verified publication of [Task5A](native-stop-lifecycle.md), without waiting
for its merge. Integrate native stops into existing execution hooks using
the [canonical plan](../plans/native-stops.md), preserving next-open decisions,
both conflict policies and the existing account/journal owners.

## Acceptance criteria

- Run the plan's full independent acceptance matrix with real native stops.
- AFTER_FILL can protect the entry bar; NEXT_BAR first activates next open.
  Existing-position replacements/cancellations take effect at the next open
  without another activation delay or retroactive application.
- Reject an immediately protected new entry whose absolute stop is already
  triggered before any fill/fee; record the failure. A previously valid
  replacement crossed by an opening gap instead activates and exits at open.
- Long/short touches and adverse gaps use the defined price rules, protecting
  the entire current net quantity and charging existing costs exactly once.
- Exercise both policy enums through the public Backtester API and verify
  serialized policy metadata, defaults and isolated grid configuration.
- Both rebase policies, partial reductions, new-side protection on reversal and
  lifecycle invalidation work with explicit decisions and automatic rebalances.
- Stop-only updates do not create extra target instructions. Opening/intrabar
  ordering follows the existing conflict policies and all events are audited.
- Validate required protected-bar OHLC without changing unprotected event or
  vectorized contracts. Preserve snapshot hashes, frequencies, isolated grid
  state, failed-run evidence and truthful final pending protection.
- Preserve target-only and fake-hook regression assertions; add real-stop cases.
  Update current-capability documentation without claiming Task6 or robustness.

## Constraints

Follow [AGENTS.md](../../AGENTS.md), [WORKFLOW.md](../WORKFLOW.md) and canonical
plan. Ralph owns validation, independent review, commit and push. Use
feat-native-stop-execution in a fresh worktree based on the exact verified
published Task5A commit. The operator creates a PR against that predecessor
branch after successful publication; never merge it. Preserve normal budgets
and blocker rules; do not alter completed queue state.
Reuse the ledger, funding/settlement, fees and audit mechanisms; no duplicate
accounting or relaxation of genuine-deficit failures. Never weaken assertions.
No take-profit/trailing/stop-limit, per-entry lots, slippage/liquidity/partial
fills, live/multiasset/margin/FX features, scenario runner or tooling changes.

## Context

Read predecessor lifecycle types/tests, event_execution.py opening and intrabar
phases, trading_ledger.py, snapshot/frequency/grid regressions,
[architecture](../ARCHITECTURE.md), [test goals](../../tests/README.md), and
[bug workflow](../bugs/README.md). The entire current net position is protected;
an entry-relative stop is not a separately managed entry lot.

## Verification

TDD with literal independent fill/fee/equity expectations, exact-touch and gap
boundaries, valid replacement gaps, invalid new-entry guards and both directions.
Run full quality and required independent implementation review. Persist
qualifying findings and index entries even when fixed. No native-stop test,
review, merge or release is claimed by this planning document.
