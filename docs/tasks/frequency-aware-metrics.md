# Task 2: Add frequency-aware metrics

## Approved scope

The user requested frequency-aware metrics as the second task, after the accepted
[OHLCV/DataFrame task](ohlcv-data-input.md). The
[plan](../plans/frequency-aware-metrics.md) owns its proposed API, factor
precedence, formulas, exclusions, and acceptance matrix.

Status: the user authorized Ralph execution of both tasks in the
[task order](library-queue.json), with routine implementation decisions handled
autonomously. This task depends on Task 1. Execution authorization does not waive
checks, budgets, review, or the prerequisite merge gate.

## Acceptance criteria

- Implement explicit annualization with preserved legacy defaults and numerical
  conventions according to the plan; interval metadata alone must not silently
  choose a calendar or annualization factor.
- Meet every TDD matrix row with independent expected values, consistent factor
  propagation, truthful snapshot provenance, and existing assertions preserved.
- Update only affected current-capability documents when implementation lands.
- Complete the mandatory workflow checks/review and report actual outcomes and
  remaining limitations before declaring implementation complete.

## Constraints and context

Follow [AGENTS.md](../../AGENTS.md) and [WORKFLOW.md](../WORKFLOW.md). Reuse the
accepted Task 1 dataclasses and central metric implementation. Preserve existing
execution, units, result columns, arithmetic annual return, and risk-free-rate
convention. No resampling, calendar service, event engine, dependency, or unrelated
validation changes. Read the source/tests linked by the plan before implementation.

When run through [Ralph](../RALPH.md), Task 1's published commit
must be an ancestor of the refreshed default branch before Task 2 starts. The
controller owns checks, review, commit, push, and PR-description preparation;
it never merges the prerequisite automatically.

## Verification

Follow the plan's offline TDD matrix and the complete workflow gates. Report
actual failing/passing evidence, checks not run, and qualifying
[bug reports](../bugs/README.md). No implementation tests have been run by creating
this planning handoff.
