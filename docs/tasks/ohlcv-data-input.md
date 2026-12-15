# Task 1: Add OHLCV and DataFrame input

## Approved scope

The user selected a small first increment: OHLCV with optional volume,
Instrument metadata, custom columns, and backward-compatible DataFrame input.
They specified warning and continuation when OHL columns are absent, and an
error when close is absent. They accepted frozen `Instrument` and `DataMetadata`
standard-library dataclasses in `data_models.py`, with the fields in the plan.
They also approved an immutable `OHLCVBar` dataclass and a lazy iterator that
converts normalized DataFrame rows into bars for future event-driven use.

Status: the user authorized Ralph execution of both tasks in the
[task order](library-queue.json), with routine implementation decisions handled
autonomously. This is Task 1; [Task 2](frequency-aware-metrics.md) depends on it.
Execution authorization does not waive checks, budgets, review, or merge gates.
The [plan](../plans/ohlcv-data-input.md) owns the proposed API, precise
missing-column policy, compatibility boundaries, and implementation sequence.

## Acceptance criteria

- Implement the plan's input, identity/metadata, source-selection, copy/cache,
  and provenance contracts when implementation is separately started.
- Add the plan's OHLCVBar/iterator contract: chronological lazy conversion,
  optional fields, read-only custom extras, and isolated yielded values, without
  changing vectorized execution or introducing on_bar dispatch.
- Satisfy every row of its TDD acceptance matrix with deterministic offline
  evidence and unchanged existing regression assertions.
- Update current-capability documentation only with the implemented behavior;
  preserve the plan's exclusions and compatibility requirements.
- Complete the mandatory workflow gates and supply actual evidence, limitations,
  and a filled PR description before reporting implementation complete.

## Constraints

Follow [AGENTS.md](../../AGENTS.md) and [WORKFLOW.md](../WORKFLOW.md). Keep this
single-instrument daily increment focused; the plan is the sole detailed scope
specification. Preserve unrelated work, existing accounting and result contracts,
Poetry, the flat module layout, and all quality/review gates. Metadata remains
descriptive here; frequency-aware calculations belong only to Task 2. No MVC
framework, added dependency, or active queue is required by this handoff.
The bar iterator prepares the data boundary for
[issue #6](https://github.com/JayThadeshwar/strat-build-tool/issues/6);
TradingState, bar availability/fill timing, and event-driven execution remain
separate future work.

For the approved Ralph queue, the controller owns validation,
review, commit, push, and completed PR-description preparation under
[Ralph](../RALPH.md). The supplied planning documents and ordered queue belong
in the task branch; they do not establish that either feature is implemented.

## Context

Read [architecture](../ARCHITECTURE.md), [known issues](../KNOWN_ISSUES.md),
[test goals](../../tests/README.md), [base_strategy.py](../../base_strategy.py),
[backtester.py](../../backtester.py), and the tests linked by the plan.
The current loader retains custom DataFrame columns; the grid snapshot currently
selects only date/close. Extend the existing loading and snapshot owners instead
of adding a parallel data framework.

## Verification

Follow the plan's TDD sequence and matrix. Record actual failing/passing commands
and independently expected values. Run the complete shared quality gate and
required fresh read-only review as specified in WORKFLOW.md. Report unrun checks
and blockers explicitly; record qualifying defects through the
[bug-report workflow](../bugs/README.md). No new behavior has been tested or
implemented by creating these planning documents.
