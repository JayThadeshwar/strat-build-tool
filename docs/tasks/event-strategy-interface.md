# Issue #6 Task 1: separate strategy interfaces and typed decisions

## Approved scope

User approved implementation and stacked branches on 2026-12-15.
The [canonical plan](../plans/event-driven-execution.md) is the binding design.
Implement ONLY its interfaces: ExecutionMode, RebalancePolicy,
StopConflictPolicy, immutable ExposureTarget/CashTarget/StrategyDecision,
independent EventDrivenStrategy and event configuration. Preserve
TradingStrategy and optionally alias it as VectorizedStrategy.

## Acceptance criteria

- Explicit signed target units and strict validation: finite nonboolean scalars,
  fraction[-1,1], cash funding deferred to execution, immutable nested objects.
- Event strategy needs no generate_signals/full-frame loader; existing strategies
  need no on_bar. No auto-detection/fallback.
- Add explicit enum selection to actual run_backtest; omitted mode preserves
  vectorized behavior. ON_BAR until Task3 produces a clear not-implemented error,
  never a misleading successful vectorized run. Preserve grid failure reporting.
- Callback typing handles TradingState's deferred Task2 definition deliberately;
  no missing-module runtime imports.
- Meaningful tests cover invalid targets/enums, both independent contracts,
  wrong routing, immutability and unchanged existing SMA/EMA callers.
- Include all operator-supplied plan/task/queue docs in this task branch.
  Update current-capability docs/test goals only for delivered interfaces.

## Constraints

Follow [AGENTS.md](../../AGENTS.md), [WORKFLOW.md](../WORKFLOW.md) and the plan.
Ralph owns branch, gates, independent review, commit/push and PR description.
Base is published frequency metrics commit3388d01, explicitly approved even
without merge. No branch switching or state/counter edits. No ledger/loop/stops,
robustness runner, packaging/dependency/tooling changes or weakened assertions.
Search/reuse appropriate helpers. Preserve frequency and data contracts.

## Context

Read base_strategy.py, backtester.py, data_models.py, strategy tests,
[architecture](../ARCHITECTURE.md), [test goals](../../tests/README.md) and
[bug workflow](../bugs/README.md). Source issue:
https://github.com/JayThadeshwar/strat-build-tool/issues/6 .
User decisions supersede its abstract callback and auto-detection.

## Verification

Behavioral TDD: meaningful assertions fail first (not just missing imports),
then focused passes. Complete workflow gates and independent review are required.
Report actual evidence, scores, limitations and significant bug IDs.
This task alone does not claim executable event simulation.
