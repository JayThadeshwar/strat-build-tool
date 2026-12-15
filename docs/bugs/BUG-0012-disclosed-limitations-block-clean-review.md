# BUG-0012: Disclosed limitations incorrectly block an otherwise clean review

| Field | Value |
| --- | --- |
| ID | BUG-0012 |
| Status | resolved |
| Severity | moderate |
| Discovered | 2026-12-15 |
| Updated | 2026-12-15 |
| Component | Ralph structured review-assessment prompt |
| Tested revision | `c8f6789278a599d536bbf97d5f85562e340efe50` plus uncommitted runner on `feat-ralph-task-runner`; actual Codex CLI 0.172.0 review/assessment |
| Affected revisions | New uncommitted assessment prompt requiring no unresolved limitations of any kind |
| Discovery source | Actual clean formal review followed by a rejecting structured assessment |
| Related work | [BUG-0007](BUG-0007-review-prose-schema-assumption.md) introduced the two-call integration; no GitHub issue |

## Summary and impact

The structured assessor rejected a formal review that explicitly found no
actionable defects. Its prompt required no unresolved limitations, so it treated
accepted, disclosed operating boundaries as blockers: model-dependent assessment,
manual orphan cleanup after SIGKILL, and unverified hosted publication.

Severity is moderate because this adds an unapproved completion gate and blocks
otherwise reviewable work. Requiring a live task push before its approval would
also conflict with the workflow's checks/review-before-push sequence. No finding
was waived and no existing assertion was weakened to address this defect.

## Expected behavior and contract

[WORKFLOW.md](../WORKFLOW.md#fresh-second-pass-review) blocks actionable findings,
incomplete review output, and unmet required gates. Its handoff also requires
disclosure of actual limitations and unrun checks; disclosure is not itself a
failure. The [approved plan](../plans/ralph-task-runner.md) leaves additional live
checks subject to actual requirements and does not promise automatic SIGKILL
cleanup or semantic proof of model decisions. The assessor must distinguish
accepted constraints from evidence violating a task requirement.

## Reproduction

An actual formal review on CLI 0.172.0 concluded:

> No actionable defects found across the changes from c8f6789, including untracked task files.

The raw review is preserved in the development artifact
`/private/tmp/strat-build-ralph-final-review/logs/final-review/1797315093331284000-review.md`.
The structured result at
`/private/tmp/strat-build-ralph-final-review-result.json` returned
`approved=false` with three blocker IDs, solely for the disclosed boundaries
listed above. These are development-session artifacts, not repository inputs.

## Actual versus expected results

Actual: three invented blocking findings despite the formal review's explicit
no-actionable-defects conclusion. Its reason stated that limitations prevented
approval under the prompt's rule. Expected: retain those limitations in the
assessment reason/handoff while approving a completed clean review when required
acceptance criteria and gates pass. A limitation that actually violates a task
requirement must still block approval.

## Evidence and cause

The original [adapter prompt](../../scripts/ralph_process.py) required
`no actionable findings or unresolved limitations`. That overbroad conjunction
caused the assessor to promote known constraints into defects without a violated
acceptance criterion. The actual raw/structured pair establishes this mismatch;
it is not a claim that the underlying review findings were dismissed.

## Suggested resolution

Implemented: limit blocking decisions to actionable findings, unmet task acceptance criteria,
required workflow checks, and limitations that violate those requirements. Keep
accepted boundaries and optional/unrequired live checks disclosed without
inventing findings. Preserve genuine findings and malformed/incomplete-review
rejection.

## Regression criteria

- [x] A completed clean formal review with these accepted boundaries receives
  approval while retaining their disclosure.
- [ ] Actionable findings and unmet required acceptance criteria still block.
- [x] No pre-approval push or unrequested live check becomes a prerequisite in
  the verified replay.

## Resolution and verification

- Fix reference: [65ed8d18986731ada4dc3a4226707f52c72acb51](https://github.com/JayThadeshwar/strat-build-tool/commit/65ed8d18986731ada4dc3a4226707f52c72acb51).
- Regression evidence: Actual rejecting assessment above, followed by a live
  replay of that historical clean review with the corrected assessor. The replay
  returned `approved=true`, `findings=[]`, and `blocker_ids=[]`, recorded at
  `/private/tmp/strat-build-ralph-assessment-replay-result.json`. This verifies
  classification of the old review; it is **not approval of the current code**.
- Checks performed: Inspected the actual clean review, rejecting JSON, approved
  scope, and assessment prompt. No test assertions were weakened or findings
  waived.
  Final verification passed; see the record below.
- Remaining limitations: Review classification remains model-dependent; this
  correction does not claim semantic proof or automatic uncatchable-kill cleanup.
- Availability: Committed on `feat-ralph-task-runner`; not merged or released.
- Final verification: [2026-12-15 quality and review record](../plans/ralph-task-runner.md#verification)
  covers the committed fix, including 374 passing tests and both strict Pylint
  scopes. Historical reproduction results above remain unchanged.

## History

- 2026-12-15: Actual structured assessment rejected an explicitly clean review
  because its prompt elevated disclosed constraints into blockers; narrowed
  acceptance-based classification and verification started.
- 2026-12-15: Live replay of the historical clean review passed with empty
  findings/IDs under the corrected rule. Current-code final review remains a
  separate gate.
- 2026-12-15: Resolved at `65ed8d18986731ada4dc3a4226707f52c72acb51` after
  final quality gates and independent review; branch remains unmerged.
