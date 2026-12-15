# BUG-0016: Repairable source failures stop as infrastructure errors

| Field | Value |
| --- | --- |
| ID | BUG-0016 |
| Status | resolved |
| Severity | moderate |
| Discovered | 2026-12-15 |
| Updated | 2026-12-15 |
| Component | Quality failure classification / Ralph repair eligibility |
| Tested revision | `c8f6789278a599d536bbf97d5f85562e340efe50` plus uncommitted runner on `feat-ralph-task-runner` |
| Affected revisions | New uncommitted runner; no released/default-branch runner implicated |
| Discovery source | Independent review claim, confirmed with real Git/pytest subprocesses |
| Related work | [BUG-0015](BUG-0015-quality-infrastructure-authorizes-repair.md), inverse classification failure |

## Summary and impact

Git whitespace findings and pytest collection errors can return exit 2. The
runner treats these ordinary source diagnostics as infrastructure failure,
stopping immediately rather than allowing a bounded repair. Severity is
moderate: affected tasks require manual resume despite repairable source errors.
The failed quality gate still blocks publication.

## Expected behavior and contract

The [runner repair policy](../RALPH.md#limits-blockers-and-resume) distinguishes
repairable diagnostics from unavailable tools, malformed evidence, and process
failures. Check-specific source diagnostics must remain eligible for bounded
repair; genuine infrastructure failures must still stop immediately.

## Reproduction

On macOS with Python 3.11.4, Git 2.41.0 and pytest 8.4.2, a temporary Git
repository with a staged Markdown line ending in a space yields exit 2 from
`git diff --check HEAD`. A temporary `test_broken.py` importing nonexistent
`missing_quality_repro_dependency` yields exit 2 from `python -m pytest -q
test_broken.py`, with an `ERROR collecting test_broken.py` diagnostic.

Tracked offline reproductions:

```sh
poetry run pytest -q tests/test_quality_git.py tests/test_quality.py \
  -k 'whitespace_failure or real_collection'
```

Before implementation: **4 failed, 45 deselected**. Three failures expose
classification: staged/unstaged variants of
`test_whitespace_failure_is_repairable_without_staging` and
`test_real_collection_error_is_repairable`. The fourth is separately tracked
as [BUG-0018](BUG-0018-untracked-files-skip-whitespace-check.md).

## Actual versus expected results

Observed: `infrastructure_failure` returns `True` for actual exit-2 whitespace
and collection diagnostics. Expected: `False`, leaving these failed checks
repairable within existing limits. Interrupts, usage failures, missing tools,
and malformed evidence must remain infrastructure failures.

## Evidence and cause

[infrastructure_failure](../../scripts/quality.py) originally accepts only
exit 0 or 1 for non-Pylint checks. Real subprocess evidence establishes that
the same exit number has different meanings across supported check commands.
BUG-0015 instead concerns invalid infrastructure evidence authorizing repair;
the demonstrated error and required correction here run in the other direction.

## Suggested resolution

Implemented: accept Git whitespace exit 2 as repairable, including no-index
exit 3 when checking new additions. Pytest exit 2 is repairable only with
collection-error diagnostics and without keyboard-interrupt/internal-error
evidence. Preserve immediate stops for unavailable or invalid execution.

## Regression criteria

- [x] Git whitespace findings and pytest collection errors remain repairable.
- [x] Actual tool/invocation/interruption failures still stop immediately.

## Resolution and verification

- Fix reference: [65ed8d18986731ada4dc3a4226707f52c72acb51](https://github.com/JayThadeshwar/strat-build-tool/commit/65ed8d18986731ada4dc3a4226707f52c72acb51).
- Regression tests: The named real-subprocess tests above and controller cases
  in [test_ralph_infrastructure.py](../../tests/test_ralph_infrastructure.py),
  including `test_source_exit_two_clears_verification_for_implementation_repair`.
- Checks performed: Pre-fix focused command produced **4 failed, 45
  deselected**. After the fix, `poetry run pytest -q tests/test_quality.py
  tests/test_quality_git.py tests/test_ralph_infrastructure.py` produced **67
  passed**. Targeted Ruff lint/format and `git diff --check` passed;
  final verification passed; see the record below.
- Remaining limitations: Classification depends on check-specific evidence;
  no live model repair or remote publication was attempted by these tests.
- Availability: Committed on `feat-ralph-task-runner`; not merged or released.
- Final verification: [2026-12-15 quality and review record](../plans/ralph-task-runner.md#verification)
  covers the committed fix, including 374 passing tests and both strict Pylint
  scopes. Historical reproduction results above remain unchanged.

## History

- 2026-12-15: Real subprocesses confirmed the reported classification error;
  regression tests failed before implementation.
- 2026-12-15: Check-specific classification passed source-repair and
  infrastructure-stop regressions without changing attempt limits.
- 2026-12-15: Resolved at `65ed8d18986731ada4dc3a4226707f52c72acb51` after
  final quality gates and independent review; branch remains unmerged.
