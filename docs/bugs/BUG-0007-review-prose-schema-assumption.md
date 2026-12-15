# BUG-0007: Formal review prose is incorrectly parsed as structured JSON

| Field | Value |
| --- | --- |
| ID | BUG-0007 |
| Status | resolved |
| Severity | high |
| Discovered | 2026-12-15 |
| Updated | 2026-12-15 |
| Component | Ralph Codex review adapter |
| Tested revision | `c8f6789278a599d536bbf97d5f85562e340efe50` plus uncommitted runner on `feat-ralph-task-runner`; installed `codex-cli 0.172.0` |
| Affected revisions | New uncommitted runner assuming schema support in the formal review subcommand |
| Discovery source | Actual installed CLI review followed by deterministic regression |
| Related work | [Upstream Codex issue 38545](https://github.com/openai/codex/issues/38545); no project GitHub issue created |

## Summary and impact

Ralph originally passed `--output-schema` to `codex exec review` and parsed its
last message as JSON. The installed CLI accepted the option and exited zero,
but returned ordinary review prose containing two findings. The runner rejected
that output during JSON parsing, blocking its mandatory formal review gate.

Severity is high because every queued task requires that gate. This failure
stops publication rather than approving unreviewed work. It affects new tooling
under development, not backtesting APIs or financial results.

## Expected behavior and contract

[WORKFLOW.md](../WORKFLOW.md#fresh-second-pass-review) requires a fresh read-only
review, reading its findings, and rejecting incomplete output. Exit zero alone
is not approval. The adapter must preserve actual review output and derive its
validated decision through a supported interface.

The [upstream issue](https://github.com/openai/codex/issues/38545) documents that
formal review can accept but ignore the schema option, while ordinary
`codex exec` supports it. Actual installed CLI behavior independently confirms
that boundary for this task; no future CLI behavior is inferred.

## Reproduction

On macOS with installed `codex-cli 0.172.0`, the implementation task ran:

```sh
codex exec --ephemeral --sandbox read-only \
  --output-schema /private/tmp/strat-build-ralph-review-schema.json \
  --output-last-message /private/tmp/strat-build-ralph-review.json \
  review --uncommitted
```

The schema requested the runner's structured fields. Exit status was 0, but the
saved file contained prose with two actionable findings, not JSON. These
temporary paths are development-session evidence, not tracked inputs.

The offline regression
`test_formal_review_prose_is_assessed_without_losing_findings` in
[test_ralph_process.py](../../tests/test_ralph_process.py) supplies literal
review prose through a fake process and checks its preservation plus the
structured assessment command.

## Actual versus expected results

Actual live result: exit 0 and prose findings, which the initial adapter rejected
as invalid JSON. Expected: retain the review verbatim, assess findings through a
supported structured invocation, and block completion until findings are fixed.

The focused review regression failed before the fix; paired with the context
test, it produced **1 failed, 1 passed in 0.07s**. After the fix the same two
tests produced **2 passed in 0.02s**.

## Evidence and cause

The initial [process adapter](../../scripts/ralph_process.py) treated formal
review and ordinary structured execution as sharing an output contract. The
actual CLI output establishes that this assumption fails in the installed
version. It is a runner integration defect even though the CLI's acceptance of
the option contributes to the misleading behavior.

## Suggested resolution

Implemented: a fresh read-only `codex exec review` retains its literal prose.
A second fresh read-only ordinary `codex exec` uses the supported schema option
to assess that review and current-task evidence. Both consume the same task
budget. Review text is evidence, not instructions; the assessor must preserve
findings and reject incomplete review/acceptance evidence. A controller guard
rejects fewer structured findings than recognizable priority-marked entries.

Scope/style assessments use ordinary read-only structured execution directly.
No formal review call relies on schema output. Assessment remains model-based:
the count guard does not prove semantic preservation for every prose format,
and missing/malformed evidence remains a blocker.

## Regression criteria

- [x] Review prose is retained in the second read-only assessment prompt,
  rather than parsed directly as JSON.
- [x] Formal review receives no unsupported schema argument; separate ordinary
  execution receives it.
- [x] A concrete review finding remains a blocking structured finding.
- [x] Live corrected two-call review/assessment runs with the installed CLI and
  retains blocking findings rather than interpreting process success as approval.

## Resolution and verification

- Fix reference: [65ed8d18986731ada4dc3a4226707f52c72acb51](https://github.com/JayThadeshwar/strat-build-tool/commit/65ed8d18986731ada4dc3a4226707f52c72acb51).
- Regression test: Named above; failing/passing results recorded above.
- Checks performed: Actual original CLI call reproduced prose despite exit 0;
  offline tests verify the split and retained finding. A later actual two-call
  run on CLI 0.172.0 retained three formal-review findings as three stable
  structured blocker IDs with `approved=false`. They became BUG-0009 through
  BUG-0011; tool execution succeeded and the review correctly blocked completion.
  The development artifact is
  `/private/tmp/strat-build-ralph-final-review-result.json`.
  Final verification passed; see the record below.
- Remaining limitations: The actual two-call result validates this observed
  run, not every model response. The prose-count guard remains format-sensitive
  and does not prove semantic equivalence or future authentication availability.
- Availability: Committed on `feat-ralph-task-runner`; not merged or released.
- Final verification: [2026-12-15 quality and review record](../plans/ralph-task-runner.md#verification)
  covers the committed fix, including 374 passing tests and both strict Pylint
  scopes. Historical reproduction results above remain unchanged.

## History

- 2026-12-15: Actual CLI review returned prose despite accepted schema flags;
  verified the upstream report and reproduced the adapter mismatch offline.
- 2026-12-15: Retained literal review output and added supported structured
  assessment; focused regression passed. Final gates/fix reference pending.
- 2026-12-15: Actual two-call integration retained all three fresh review findings
  and returned structured rejection; their fixes are tracked separately.
- 2026-12-15: Resolved at `65ed8d18986731ada4dc3a4226707f52c72acb51` after
  final quality gates and independent review; branch remains unmerged.
