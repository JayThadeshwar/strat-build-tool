# BUG-NNNN: Describe the observed failure

| Field | Value |
| --- | --- |
| ID | BUG-NNNN |
| Status | needs-triage |
| Severity | unassessed |
| Discovered | YYYY-MM-DD |
| Updated | YYYY-MM-DD |
| Component | Module / public API |
| Tested revision | Full commit SHA and relevant uncommitted differences |
| Affected revisions | Confirmed revision(s); introduction unknown unless verified |
| Discovery source | Review, user report, test, or investigation; link if available |
| Related work | Report IDs, GitHub issues, or PRs; none if absent |

## Summary and impact

Describe the failure, affected inputs/callers, consequence, severity rationale,
and any verified workaround. State the boundaries of what was tested.

## Expected behavior and contract

Describe the expected result and link its API, documentation, test, or agreed
requirement. Separate established behavior from a proposed design change.

## Reproduction

Record relevant OS, Python and dependency versions, configuration, and input
data assumptions. Supply a minimal self-contained example or a tracked test and
the exact command to run from the repository root. Prefer deterministic offline
inputs. State reproducibility and any prerequisites or blocked steps.

## Actual versus expected results

Show concrete outputs, exceptions, or numerical values with units and tolerance
where relevant. If not reproduced, label that explicitly instead of inventing
an observed result.

## Evidence and cause

Link relevant source and test paths (use a commit permalink for historical code).
Distinguish verified observations from suspected causes. State unknowns and
what evidence would confirm or dismiss the concern.

## Suggested resolution

Optional approach, workaround, and compatibility considerations. Use `Not yet
determined` if the investigation has not established an appropriate fix.

## Regression criteria

- [ ] State an observable outcome and an independently established expectation.
- [ ] Cover relevant boundaries or configurations and existing caller behavior.

## Resolution and verification

- Fix reference: Not fixed.
- Regression test: Not added.
- Checks performed: Commands, revision, and actual outcomes; list blocked checks.
- Remaining limitations: Unknown / describe.
- Availability: State branch/merge/release evidence when known; do not infer it.

## History

- YYYY-MM-DD: Discovery, evidence/status changes, and resolution as they occur.
