# BUG-0017: Final review omits current-task clarifications

| Field | Value |
| --- | --- |
| ID | BUG-0017 |
| Status | resolved |
| Severity | moderate |
| Discovered | 2026-12-15 |
| Updated | 2026-12-15 |
| Component | Ralph final-review context |
| Tested revision | `c8f6789278a599d536bbf97d5f85562e340efe50` plus uncommitted runner on `feat-ralph-task-runner` |
| Affected revisions | New uncommitted runner; introduction outside this development work not established |
| Discovery source | Independent review claim, confirmed by pre-fix regression tests |
| Related work | [BUG-0008](BUG-0008-cross-task-clarification-context.md), task-context isolation |

## Summary and impact

Implementation receives the selected task's resume answers, but final review
receives only the original approved Markdown and amendments. A clarified task
can therefore be judged against superseded requirements. Severity is moderate:
the reproduced omission affects a supported resume workflow, while an actual
incorrect model verdict or publication was not observed.

## Expected behavior and contract

[WORKFLOW.md](../WORKFLOW.md#fresh-second-pass-review) requires review against
current-task requirements. Both formal review and structured assessment must
receive the current task's explicit clarifications, excluding unrelated and
untagged answers as required by task-context isolation.

## Reproduction

On macOS, Python 3.11.4 and pytest 8.4.2, the offline tests in
[test_ralph_context.py](../../tests/test_ralph_context.py) use approved Markdown
requesting JSON and a current-task answer stating `Export CSV instead of JSON;
this replaces the task format.` Process fakes capture actual prompt handoffs.

```sh
poetry run pytest tests/test_ralph_context.py -q
```

Before the fix: **2 failed, 1 passed**. The failing tests are
`test_review_receives_current_clarification` and
`test_formal_review_and_assessment_preserve_current_clarification`.

## Actual versus expected results

Observed: captured final-review context lacks `Export CSV instead of JSON`.
Expected: that current-task answer is present in both review calls, while
`UNRELATED_PREVIOUS_CONTEXT` and `UNTAGGED_CONTEXT` remain absent.

## Evidence and cause

[Runner.review](../../scripts/ralph.py) originally includes approved Markdown
and amendments but omits task-bound answers. The formal review adapter derives
both prompts from this incomplete input. This differs from BUG-0008: the
current requirement is missing, rather than another task's requirement leaking.

## Suggested resolution

Implemented: reuse `task_answers` for implementation and final-review context.
Pass the selected answers through both fresh review calls without adding
earlier task conversation.

## Regression criteria

- [x] Both formal review and structured assessment include the current answer.
- [x] Prior-task and untagged answers remain absent from implementation/review.

## Resolution and verification

- Fix reference: [65ed8d18986731ada4dc3a4226707f52c72acb51](https://github.com/JayThadeshwar/strat-build-tool/commit/65ed8d18986731ada4dc3a4226707f52c72acb51).
- Regression tests: The two named prompt-handoff tests above.
- Checks performed: Focused pre-fix run produced **2 failed, 1 passed** for the
  intended missing-clarification assertions. After the fix, `poetry run pytest
  tests/test_ralph_context.py tests/test_ralph_process.py -q` produced **17
  passed**. Including `tests/test_ralph_integration.py` and
  `tests/test_ralph_verification.py` produced **27 passed in 10.88s**. Targeted
  Ruff lint/format and `git diff --check` passed;
  final verification passed; see the record below.
- Remaining limitations: Prompt tests do not establish model behavior or live
  Codex availability.
- Availability: Committed on `feat-ralph-task-runner`; not merged or released.
- Final verification: [2026-12-15 quality and review record](../plans/ralph-task-runner.md#verification)
  covers the committed fix, including 374 passing tests and both strict Pylint
  scopes. Historical reproduction results above remain unchanged.

## History

- 2026-12-15: Reproduced omission before implementation; scoped fix started.
- 2026-12-15: Shared the task filter and verified both review handoffs retain
  only current-task clarifications.
- 2026-12-15: Resolved at `65ed8d18986731ada4dc3a4226707f52c72acb51` after
  final quality gates and independent review; branch remains unmerged.
