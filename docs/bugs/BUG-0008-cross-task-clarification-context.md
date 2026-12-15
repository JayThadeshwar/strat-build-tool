# BUG-0008: A fresh task receives unrelated earlier-task clarifications

| Field | Value |
| --- | --- |
| ID | BUG-0008 |
| Status | resolved |
| Severity | moderate |
| Discovered | 2026-12-15 |
| Updated | 2026-12-15 |
| Component | Ralph task prompt and resume answers |
| Tested revision | `c8f6789278a599d536bbf97d5f85562e340efe50` plus uncommitted runner on `feat-ralph-task-runner`; original behavior reconstructed after the fix |
| Affected revisions | New uncommitted runner passing the entire queue's answers into each task prompt |
| Discovery source | Implementation inspection and controlled reconstruction regression |
| Related work | [Fresh-session workflow](../WORKFLOW.md#start-an-independent-task); no GitHub issue |

## Summary and impact

The initial task prompt serialized the queue's complete `answers` history.
Starting a fresh Codex process therefore still carried earlier tasks' user
clarifications into an independent task. A clarification about one task's scope
could influence a different approved task even though no conversation was
resumed.

Severity is moderate because context isolation is a core runner contract and
answers can contain task-specific scope decisions. The reproduced effect is
prompt contamination, not an observed unauthorized edit, data disclosure, or
publication bypass. New development tooling is affected; library/accounting
behavior is unchanged.

## Expected behavior and contract

[WORKFLOW.md](../WORKFLOW.md#start-an-independent-task) requires independent
tasks to receive their own request and relevant current-task evidence without
inherited previous-task conversation. A fresh process alone is insufficient
when its prompt explicitly includes unrelated earlier clarifications. The
current task must receive its own answers and exclude another task's answers.

## Reproduction

[test_ralph_context.py](../../tests/test_ralph_context.py),
`test_fresh_task_receives_only_its_own_clarifications`, supplies two literal
markers: `UNRELATED_PREVIOUS_CONTEXT` for task `previous`, and
`RELEVANT_CURRENT_CLARIFICATION` for task `current`. The latter must appear in
the current prompt and the former must not.

The initial uncommitted source used `json.dumps(answers)` without a task filter.
After implementing the fix, the parent agent performed a controlled
reconstruction: parse `inspect.getsource(task_prompt)` with Python AST, remove
only the assignment filtering `answers`, and run the same isolation assertion
against that reconstructed function through the loaded test's globals. Restore
the current function and rerun the assertion. This required no worktree edits.

This is explicitly **post-fix reconstruction**, not a claim that a historical
checkout or pre-implementation test run was executed. The development
environment uses macOS and Python 3.11.4. The current test can be run with:

```sh
poetry run pytest tests/test_ralph_context.py -q
```

## Actual versus expected results

The reconstructed unfiltered function failed the same isolation assertion:
`UNRELATED_PREVIOUS_CONTEXT` appeared in the next task's prompt. Restoring the
current filtered function passed. The ordinary current test also passed.
Expected: retain only `RELEVANT_CURRENT_CLARIFICATION` for task `current`.

## Evidence and cause

The initial [task_prompt](../../scripts/ralph.py) serialized all answers without
binding them to the selected task. The source observation and controlled
reconstruction establish the concrete unwanted context. They do not establish
that any worker acted on an unrelated answer.

## Suggested resolution

Implemented: bind each explicit resume answer to the current task's ID and
filter prompt answers to that ID. Keep queue evidence durable, but give each
fresh worker only its own clarifications. Untagged historical answers do not
silently become global authorization.

## Regression criteria

- [x] The current task receives its own literal clarification marker.
- [x] A prior task's marker is absent from the current task's prompt.
- [ ] Live independent workers demonstrate the same isolation end to end.

## Resolution and verification

- Fix reference: [65ed8d18986731ada4dc3a4226707f52c72acb51](https://github.com/JayThadeshwar/strat-build-tool/commit/65ed8d18986731ada4dc3a4226707f52c72acb51).
- Regression test: The named context-isolation test passes.
- Checks performed: Original-source inspection; reconstructed unfiltered
  function failed the same assertion after the fix; current filtered function
  passed.
  Final verification passed; see the record below.
- Remaining limitations: This validates prompt construction, not model behavior
  or a hostile-code security boundary. No live cross-task leak was executed.
- Availability: Committed on `feat-ralph-task-runner`; not merged or released.
- Final verification: [2026-12-15 quality and review record](../plans/ralph-task-runner.md#verification)
  covers the committed fix, including 374 passing tests and both strict Pylint
  scopes. Historical reproduction results above remain unchanged.

## History

- 2026-12-15: Identified whole-queue answer serialization and added task binding
  and filtering. Current isolation test passed.
- 2026-12-15: Reconstructed only the removed filter after the fix, observed the
  same isolation assertion fail, and restored the passing current function.
- 2026-12-15: Resolved at `65ed8d18986731ada4dc3a4226707f52c72acb51` after
  final quality gates and independent review; branch remains unmerged.
