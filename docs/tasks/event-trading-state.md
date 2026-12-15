# Issue #6 Task 2: immutable TradingState and audited net-position ledger

## Approved scope

Implement the state/accounting/journal portion of the
[canonical plan](../plans/event-driven-execution.md) on verified Task1.
User chose one averaged net position with properly logged audit trail.
Build immutable snapshots and engine-owned mutable ledger primitives.

## Acceptance criteria

- State truthfully separates cash/equity, signed quantity/value, actual exposure,
  average entry, gross realized/unrealized P&L, fees, active target, policy and
  pending/protection context. Nested values immutable.
- Fractional-quantity fills debit fees once. Same-side additions, reductions,
  flattening, reversals and shorts obey plan equations; zero fills cost nothing.
- Immutable ordered audit records carry parent IDs, bar/phase, fill/cost details,
  before/after ledger and reasons. Link reversal portions without doubled fees.
- Old snapshots/records never change; no global state or full-history copies per
  snapshot. Deterministic records and isolation across independent ledgers.
- Wire Task1 callback types to actual TradingState without full-frame inheritance.
- Independent numerical tests cover long/short scale-in/out, close/reversal,
  fees/no-ops, invalid fills, reconciliation and audit links. Use plan example.
- Update docs/test goals and preserve all legacy/frequency contracts.

## Constraints

Follow [AGENTS.md](../../AGENTS.md), [WORKFLOW.md](../WORKFLOW.md) and the plan.
Base is Task1's verified published commit; no merge wait or branch switch.
Ralph owns gates/review/commit/push. Do not reset budgets or weaken assertions.
Search existing helpers; a fill ledger is justified because exposure.py models
returns, not actual cash/quantity fills. No target sizing/event loop/native
stops/lot accounting/margin model or packaging/dependency/gate changes.

## Context

Read predecessor interfaces/tests, exposure.py, metric_math.py, performance.py,
[architecture](../ARCHITECTURE.md), [test goals](../../tests/README.md) and
[bug workflow](../bugs/README.md). Separate journal supersedes issue's growing
completed-trades list in callback state.

## Verification

Record meaningful red/green TDD outcomes and literal independent arithmetic,
including cash/holdings/P&L reconciliation. Full shared gates and independent
review before publication. Report actual evidence and defects, not self-attested
completion. Task3 supplies execution orchestration.
