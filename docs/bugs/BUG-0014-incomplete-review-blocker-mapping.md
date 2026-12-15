# BUG-0014: Review findings can omit their blocker identities

| Field | Value |
| --- | --- |
| ID | BUG-0014 |
| Status | resolved |
| Severity | moderate |
| Discovered | 2026-12-15 |
| Updated | 2026-12-15 |
| Component | Ralph structured review-response validation |
| Tested revision | `c8f6789278a599d536bbf97d5f85562e340efe50` plus uncommitted runner on `feat-ralph-task-runner` |
| Affected revisions | New uncommitted runner; no released/default-branch runner implicated |
| Discovery source | Fresh independent review with structured-response probe |
| Related work | [BUG-0004](BUG-0004-distinct-failures-stop-task-queue.md); no GitHub issue |

## Summary and impact

The validator accepts two findings with only one blocker ID because it compares
only whether each list is nonempty. If findings A and B carry only A's ID, then
the next review contains persistent B with B's ID, repeated-issue detection
misses B. Severity is moderate: malformed evidence can spend further attempts
contrary to the consecutive-blocker policy. It does not approve a review that
still contains findings.

## Expected behavior and contract

The [runner policy](../RALPH.md#limits-blockers-and-resume) needs a stable identity
for every finding so a surviving issue stops the queue. Incomplete mapping is
malformed review evidence and must be rejected before entering retry state.

## Reproduction

The independent review passed findings `[A, B]` with IDs `[module:A]`, followed
by findings `[B]` with IDs `[module:B]`. Both responses validated and their ID
sets did not intersect. The parameterized
`test_each_review_finding_requires_its_own_blocker_identity` in
[test_ralph_process.py](../../tests/test_ralph_process.py) covers missing and
duplicate IDs for two findings. On macOS/Python 3.11.4:

```sh
poetry run pytest tests/test_ralph_process.py::test_each_review_finding_requires_its_own_blocker_identity -q
```

Both cases failed before the fix: **2 failed in 0.07s**. No model/network call is
needed for this probe.

## Actual versus expected results

Observed: incomplete finding-to-ID mapping passed validation and the queue did
not detect consecutive B. Expected: reject the first response as malformed,
requiring complete identity evidence for every finding.

## Evidence and cause

[validate_response](../../scripts/ralph_process.py) compared `bool(findings)`
with `bool(blocker_ids)`, which cannot distinguish one ID from two. The source
and review probe establish the mapping failure.

## Suggested resolution

Implemented: require equal finding/ID counts and unique IDs before recording
review evidence. Preserve empty mappings for clean reviews and stable identity
checks; reject incomplete or ambiguous mappings without changing findings.

## Regression criteria

- [x] Two findings with one or duplicate IDs are rejected before blocker history
  is updated.
- [x] Valid complete mappings and clean empty mappings remain accepted.

## Resolution and verification

- Fix reference: [65ed8d18986731ada4dc3a4226707f52c72acb51](https://github.com/JayThadeshwar/strat-build-tool/commit/65ed8d18986731ada4dc3a4226707f52c72acb51).
- Regression test: The two parameterized cases named above.
- Checks performed: Focused command produced **2 failed in 0.07s** before the
  fix; the complete process suite then produced **14 passed in 0.57s**.
  Final verification passed; see the record below.
- Remaining limitations: Complete mapping does not prove model-supplied IDs
  identify equivalent root causes across every review.
- Availability: Committed on `feat-ralph-task-runner`; not merged or released.
- Final verification: [2026-12-15 quality and review record](../plans/ralph-task-runner.md#verification)
  covers the committed fix, including 374 passing tests and both strict Pylint
  scopes. Historical reproduction results above remain unchanged.

## History

- 2026-12-15: Independent review found nonempty-list validation insufficient;
  complete-mapping validation and regression work started.
- 2026-12-15: Required one unique ID per finding; failing validator regressions
  and the full process suite passed after the fix.
- 2026-12-15: Resolved at `65ed8d18986731ada4dc3a4226707f52c72acb51` after
  final quality gates and independent review; branch remains unmerged.
