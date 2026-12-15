# Issue #6 Task 5A: typed stop instructions and lifecycle

## Approved scope

The owner explicitly approved implementation through Ralph on 2026-12-15.
This is the first task in the [approved queue](native-stops-queue.json).
The [native-stop plan](../plans/native-stops.md) is the canonical specification.
Implement its type/lifecycle portion: distinct absolute and
entry-relative stops, both activation/rebase policies with agreed defaults,
explicit cancellation, immutable snapshots and deterministic lifecycle audit.

## Acceptance criteria

- Preserve existing StrategyDecision target calls and callback None behavior.
  Add typed stop-only/combined instructions, unambiguous unchanged/cancel
  semantics and validation of contradictory/empty instructions.
- Support AFTER_FILL default versus NEXT_BAR activation and KEEP_PRICE default
  versus RECALCULATE_ON_ADDITION for relative stops; absolute stops never rebase.
  Expose both through EventConfig and keyword-only run_backtest options, with
  enum values recorded in serializable run/snapshot metadata.
- Lifecycle tracks submitted, scheduled and active protection without exposing
  mutable runtime state. Preserve old snapshots and existing context callers.
- Unit tests independently verify fill-derived prices, weighted-average rebase,
  partial reductions, close/reversal invalidation and cancellation/replacement.
- Audit creation, scheduling, activation, replacement, rebase and cancellation
  with deterministic identity/parent links and bar phases.
- Until Task5B provides native execution, reject native commands explicitly at
  the engine boundary; existing target-only runs continue unchanged.
- Update relevant architecture, limitations, examples and test goals truthfully.

## Constraints

Follow [AGENTS.md](../../AGENTS.md), [WORKFLOW.md](../WORKFLOW.md) and the plan.
Ralph owns validation, independent review, commit and push. Work on
feat-native-stop-lifecycle from refreshed main in a fresh worktree. Include the
approved queue, both plans, all three task files, event task index and roadmap
in this first publication. Do not alter completed queues or controller state.
The operator creates the PR after successful publication; never merge it.
Reuse existing types/validators/journal owners.
No native fill triggering yet, no silent ignored commands, no extra target
rebalance for stop-only updates, no weakened assertions or tooling migrations.
The accepted stop-entry guard/replacement-gap rules must remain representable
without replacing the approved public callback.

## Context

Read event_strategy.py, event_execution.py, trading_ledger.py, current event and
ledger tests, [architecture](../ARCHITECTURE.md),
[test goals](../../tests/README.md), and [bug workflow](../bugs/README.md).
Tasks1–4 are merged; [completion record](../plans/event-driven-execution.md#completion-record).
User choices in the native-stop plan supersede the original issue pseudocode.

## Verification

Meaningful behavioral TDD: validation/lifecycle assertions fail before the
implementation, then pass with independent expected prices and immutable state.
Full shared gate and required fresh independent implementation review before
publication. Report actual outcomes, significant defects and remaining boundary:
native stop triggering arrives only in Task5B. No tests have been run for native
stop implementation merely by creating this plan.
