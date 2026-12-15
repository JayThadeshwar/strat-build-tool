# BUG-0015: Broken quality evidence incorrectly authorizes source repair

| Field | Value |
| --- | --- |
| ID | BUG-0015 |
| Status | resolved |
| Severity | moderate |
| Discovered | 2026-12-15 |
| Updated | 2026-12-15 |
| Component | Ralph quality-failure classification |
| Tested revision | `c8f6789278a599d536bbf97d5f85562e340efe50` plus uncommitted runner on `feat-ralph-task-runner` |
| Affected revisions | New uncommitted runner; no released/default-branch runner implicated |
| Discovery source | Fresh independent review with malformed-evidence probe |
| Related work | [Quality gates](../WORKFLOW.md#black-and-pylint-gates); no GitHub issue |

## Summary and impact

Invalid Pylint JSON produces an error-bearing failed check, but the runner
initially treats its check name as a repairable style failure. It remains
running with style eligibility enabled; unavailable tools similarly allow
another normal implementation attempt. Severity is moderate: infrastructure
failure is misclassified as source work, wasting attempts and violating the
required immediate-stop policy. Failed checks still prevent publication.

## Expected behavior and contract

[WORKFLOW.md](../WORKFLOW.md#black-and-pylint-gates) and the
[runner guide](../RALPH.md#limits-blockers-and-resume) require unavailable tools
and malformed evidence to stop pending explicit recovery. Extra style attempts
are authorized only by actual Black/Pylint source diagnostics.

## Reproduction

The independent reviewer supplied invalid Pylint JSON through a failed quality
record and observed continued execution plus `style_only=True`. Missing-tool
evidence also received another implementation attempt. The parameterized
`test_unavailable_quality_evidence_stops_without_retry` in
[test_ralph_infrastructure.py](../../tests/test_ralph_infrastructure.py) covers
invalid Pylint JSON, usage exit 32, missing Black, killed pytest, unavailable
Pylint version, scope failure, and unavailable interpreter. On macOS/Python 3.11.4:

```sh
poetry run pytest tests/test_ralph_infrastructure.py -q
```

Before the fix, **7 failed, 2 passed in 0.09s**: infrastructure cases did not raise
the immediate `Stop` and the loop consumed retries. Inputs are explicit offline
report payloads.

## Actual versus expected results

Observed: malformed/unavailable tooling evidence enters the repair loop.
Expected: stop immediately, retain the concrete infrastructure error, require an
explicit answer, and authorize no style repair from that invalid report.

## Evidence and cause

The initial [attempt classification](../../scripts/ralph.py) uses failed-check
names to determine style eligibility without distinguishing error-bearing
infrastructure/report failures from valid source diagnostics.

## Suggested resolution

Implemented: shared `infrastructure_failure` classification in
`scripts/quality.py` separates unavailable/malformed execution from repairable
diagnostics. `Runner.quality` saves the report, revokes style eligibility, and
raises `Stop` immediately for infrastructure failure. Legitimate score 9.5 and
pytest exit 1 remain repairable within existing limits; gates are unchanged.

## Regression criteria

- [x] Invalid Pylint JSON and unavailable tools stop without authorizing another
  implementation/style attempt.
- [x] Valid source diagnostics retain bounded repair behavior and all gates.

## Resolution and verification

- Fix reference: [65ed8d18986731ada4dc3a4226707f52c72acb51](https://github.com/JayThadeshwar/strat-build-tool/commit/65ed8d18986731ada4dc3a4226707f52c72acb51).
- Regression tests: The seven infrastructure cases and two repairable controls
  in the file named above.
- Checks performed: Focused command produced **7 failed, 2 passed in 0.09s**
  before the fix. Afterward, `poetry run pytest tests/test_ralph_infrastructure.py
  tests/test_quality.py tests/test_ralph_policy.py -q` produced **55 passed in
  0.08s**. Infrastructure cases preserve the report, stop the queue with style
  eligibility false, and consume exactly one model call/implementation attempt.
  Targeted Ruff/whitespace checks passed;
  final verification passed; see the record below.
- Remaining limitations: Tool failure classification must remain consistent
  with the quality report contract as tools evolve.
- Availability: Committed on `feat-ralph-task-runner`; not merged or released.
- Final verification: [2026-12-15 quality and review record](../plans/ralph-task-runner.md#verification)
  covers the committed fix, including 374 passing tests and both strict Pylint
  scopes. Historical reproduction results above remain unchanged.

## History

- 2026-12-15: Independent review found malformed/infrastructure errors being
  treated as source failures; classification fix and regressions started.
- 2026-12-15: Centralized infrastructure classification and preserved evidence
  before immediate stopping; seven regressions and repairable controls passed.
- 2026-12-15: Resolved at `65ed8d18986731ada4dc3a4226707f52c72acb51` after
  final quality gates and independent review; branch remains unmerged.
