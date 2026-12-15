# Issue #6 Task 6: worked mean-reversion strategy with native stops

Status: implementation and focused verification complete locally on 2026-12-15.
The [plan evidence](../plans/mean-reversion-stop-strategy.md#local-implementation-evidence)
records behavioral red/green tests, 445 passing event/stop regressions and the
successful offline module run. Full quality gates (including both Pylint
scores), independent review, commit and publication remain controller-owned
and pending; this status does not substitute for those checks.

## Approved scope

The owner explicitly approved Ralph implementation on 2026-12-15. Implement
MeanReversionWithStopLoss and an offline worked example according to the
[canonical strategy plan](../plans/mean-reversion-stop-strategy.md). This is the
third task in the [approved queue](native-stops-queue.json), dependent on verified
publication of [Task5B](native-stop-execution.md), without waiting for its merge.

## Acceptance criteria

- Separate long-only EventDrivenStrategy with lookback20, entry_threshold0.02,
  stop_distance0.05 and ExposureTarget(0.5) defaults; positive CashTarget also
  supported. Validate parameters without duplicating shared target validation.
- Bounded completed-close SMA includes the current bar. Warm up for lookback
  bars; flat entry requires strict close < SMA*(1-entry_threshold); long exit
  requires close >= SMA. Entry attaches the existing EntryRelativeStop type.
- Return None while holding unless exiting; preserve the native stop identity.
  Engine policies and automatic rebalancing retain their configured behavior.
- All fills, stop prices, fees and audit records use engine-owned functionality.
  Fresh post-stop decisions may re-enter next open; stale targets never reopen.
- Deterministic tests independently cover timing, threshold equality, fill98
  resolving stop93.1, gap/intrabar stops, normal exits, fees, causal history,
  repeated/grid isolation and both positive target types.
- Runnable offline example has at least200 valid synthetic OHLC rows, explicit
  ON_BAR mode, configuration/summary and useful audit output. No network,
  default file exports or changes to the existing network main.py example.
- README describes running the example, parameter semantics and execution flow.
  Update relevant architecture, roadmap, limitations, task status and test goals
  truthfully, without claiming broader intrabar/robustness features.

## Constraints

Follow [AGENTS.md](../../AGENTS.md), [WORKFLOW.md](../WORKFLOW.md) and the plan.
Use a fresh worker/worktree on feat-mean-reversion-stop-strategy, based on the
exact verified published Task5B commit. Ralph owns checks, independent review,
commit and push. The operator creates a ready-for-review PR against the Task5B
branch after publication; never merge it. Preserve all budgets and blocker rules.

Reuse existing utilities and do not weaken assertions. Keep the public200-row
minimum, funding constraints and default policies. No short signals, cooldown,
trailing/take-profit, strategy-local stop execution/accounting, live providers,
optimization, visualization, robustness runner or tooling migrations.

## Context

Read the canonical plan, predecessor stop types/lifecycle/tests, event_strategy.py,
event_execution.py, backtester.py, existing strategy conventions,
[architecture](../ARCHITECTURE.md), [test goals](../../tests/README.md), and
[bug workflow](../bugs/README.md). User-approved plans supersede original issue
pseudocode; native stop semantics belong to the existing engine.

## Verification

Meaningful behavioral failing-then-passing tests with independent numerical
oracles, full poetry run python -m scripts.quality, a clean offline example run,
and fresh independent review of the final task diff. Report actual commands,
test counts, both Pylint scores, review outcomes and bug-report/index changes.
No implementation checks are claimed merely by approving this task file.
