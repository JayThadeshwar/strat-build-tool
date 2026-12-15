# Bug reports and index

This directory tracks significant defects in the library and its supported
workflows. Reports are versioned with the code. Each report is the source of
truth for its evidence and resolution; this index summarizes its current state.
[Known issues](../KNOWN_ISSUES.md) remains the overview of limitations and
follow-up work. Feature proposals belong in the [roadmap](../ROADMAP.md).

## Index

| ID | Report | Severity | Status | Component | Updated |
| --- | --- | --- | --- | --- | --- |
| BUG-0001 | [Unsigned signals inflate exit costs](BUG-0001-unsigned-signal-costs.md) | high | resolved | Execution | 2026-12-15 |
| BUG-0002 | [Strategy parameters overwrite calculated metrics](BUG-0002-parameter-metric-collision.md) | high | resolved | Grid results | 2026-12-15 |
| BUG-0003 | [Commit hooks publish unreviewed task changes](BUG-0003-unreviewed-commit-hook-publication.md) | high | resolved | Ralph publication | 2026-12-15 |
| BUG-0004 | [Distinct failures prematurely stop the queue](BUG-0004-distinct-failures-stop-task-queue.md) | moderate | resolved | Ralph blocker tracking | 2026-12-15 |
| BUG-0005 | [Stale commit survives revalidation](BUG-0005-stale-commit-after-revalidation.md) | high | resolved | Ralph publication recovery | 2026-12-15 |
| BUG-0006 | [Interrupted style repair loses remaining attempts](BUG-0006-interrupted-style-attempt-eligibility.md) | moderate | resolved | Ralph attempt recovery | 2026-12-15 |
| BUG-0007 | [Formal review prose is parsed as schema JSON](BUG-0007-review-prose-schema-assumption.md) | high | resolved | Ralph Codex adapter | 2026-12-15 |
| BUG-0008 | [Earlier task clarifications enter fresh prompts](BUG-0008-cross-task-clarification-context.md) | moderate | resolved | Ralph task context | 2026-12-15 |
| BUG-0009 | [Controller termination leaves a worker alive](BUG-0009-controller-termination-leaves-worker.md) | high | resolved | Ralph interruption | 2026-12-15 |
| BUG-0010 | [Commit hook switches the published branch](BUG-0010-hook-branch-switch-publishes-wrong-ref.md) | high | resolved | Ralph publication refs | 2026-12-15 |
| BUG-0011 | [PR-description write failure blocks recovery](BUG-0011-description-write-prevents-recovery.md) | moderate | resolved | Ralph handoff persistence | 2026-12-15 |
| BUG-0012 | [Disclosed limitations block a clean review](BUG-0012-disclosed-limitations-block-clean-review.md) | moderate | resolved | Ralph review assessment | 2026-12-15 |
| BUG-0013 | [Verification retry spends implementation budget](BUG-0013-verification-retry-consumes-implementation.md) | moderate | resolved | Ralph phase recovery | 2026-12-15 |
| BUG-0014 | [Review findings omit blocker identities](BUG-0014-incomplete-review-blocker-mapping.md) | moderate | resolved | Ralph response validation | 2026-12-15 |
| BUG-0015 | [Quality infrastructure failures authorize repair](BUG-0015-quality-infrastructure-authorizes-repair.md) | moderate | resolved | Ralph failure classification | 2026-12-15 |
| BUG-0016 | [Source failures stop as infrastructure errors](BUG-0016-source-failures-stop-as-infrastructure.md) | moderate | resolved | Ralph failure classification | 2026-12-15 |
| BUG-0017 | [Final review omits current-task clarifications](BUG-0017-final-review-omits-task-clarifications.md) | moderate | resolved | Ralph review context | 2026-12-15 |
| BUG-0018 | [Untracked files skip the whitespace gate](BUG-0018-untracked-files-skip-whitespace-check.md) | moderate | resolved | Quality whitespace scope | 2026-12-15 |
| BUG-0019 | [Invalid event bar omits rejection audit](BUG-0019-invalid-event-bar-missing-rejection.md) | moderate | resolved | Event execution audit | 2026-12-15 |
| BUG-0020 | [Zero exposure retains holdings and protection](BUG-0020-zero-target-residual-holdings.md) | high | resolved | Event target sizing | 2026-12-15 |
| BUG-0021 | [Affordable targets and zero-equity exits rejected after short loss](BUG-0021-affordable-cash-target-rejected.md) | high | resolved | Event funding / flat ledger settlement | 2026-12-15 |
| BUG-0022 | [Reconstructed close rejects valid stop replacement equality](BUG-0022-stop-replacement-close-roundoff.md) | moderate | resolved | Native stop lifecycle submission | 2026-12-15 |
| BUG-0023 | [Native execution rejection points to an unrelated decision](BUG-0023-stop-rejection-origin.md) | moderate | in-progress | Native stop execution audit; source repair verified locally, controller verification/publication pending | 2026-12-15 |

The collection includes resolved library defects and runner defects reproduced
during development of new tooling. It is not an exhaustive audit of every
limitation or a claim that other concerns are verified bugs.

## When to create a report

Create a report when evidence identifies a defect materially affecting
accounting, signal timing, metrics, data integrity, public API behavior,
reproducibility, truthful run reporting, or installation in a supported setup.
Record significant defects even when fixed during the same task. The impact
threshold applies to a supported custom strategy as well as built-in strategies.

Formatting, naming preferences, and small maintainability suggestions normally
remain review comments. Proposed capabilities and deliberately documented
limitations remain in the roadmap or known-issues overview unless evidence
establishes a violated contract. Cite the contract instead of inventing expected
behavior. Plausible material defects without sufficient evidence can be recorded
as `needs-triage`; distinguish observations from hypotheses and state what is
needed to confirm them.

## Severity and status

Severity measures demonstrated impact and affected scope, not scheduling urgency.
An upstream review priority such as P2 can be noted as context; it is not an
automatic severity mapping.

| Severity | Meaning |
| --- | --- |
| critical | Broad failure or corruption of core results/data with no practical workaround. |
| high | Materially wrong accounting, metrics, or data, or a blocked core workflow for an identified class of supported inputs. |
| moderate | A meaningful functional failure with narrower impact or an effective workaround. |

Use `unassessed` temporarily when evidence is insufficient to assign severity.
Explain the severity in the impact section; do not infer production losses from
a synthetic backtest. Minor review comments do not need numbered reports.

| Status | Evidence required |
| --- | --- |
| needs-triage | Concrete concern, known evidence, and missing verification identified. |
| confirmed | Reproduction or conclusive evidence on a named revision establishes the contract violation. |
| in-progress | A confirmed defect has an identified fix underway; link the work when available. |
| resolved | Fix reference and verification show the regression criteria pass on a named revision. |
| dismissed | Evidence explains why this is not a defect, or links the canonical duplicate. |

A fix in a branch can be `resolved` on that revision without being merged or
released. State that distinction in the resolution; never imply deployment from
a passing test. A deferred defect stays confirmed, with the deferral explained.
Reopen a report if the same defect persists or recurs, recording new evidence.

## Creating and maintaining reports

1. Search this index, reports, and the known-issues overview for duplicates.
   Update an existing report when the cause and symptom match. Keep independent
   defects separate even when discovered in one review.
2. Copy [TEMPLATE.md](TEMPLATE.md) to `BUG-NNNN-short-description.md` using the
   next unused numeric ID. Coordinate IDs when agents work in parallel and
   resolve collisions before integration. Never reuse or renumber published IDs.
3. Fill all sections. Use `unknown` or `not applicable` with an explanation where
   necessary. Record the actual commit and relevant working-tree differences;
   do not substitute a branch name for immutable reproduction provenance.
4. Prefer minimal synthetic, offline reproductions with literal expected values.
   Record relevant Python/dependency versions, exposure settings, and data
   assumptions. If external data is essential, identify its snapshot/hash and
   access requirements. Keep secrets and private data out of reports.
5. Add or update the index row and link from the relevant known-issues entry in
   the same change. Keep status and severity consistent. Reports hold details;
   the overview should not duplicate them.
6. Before fixing a confirmed bug, add a meaningful regression test and observe
   it fail. Record exact checks and outcomes; never claim an unrun test passed.
   Reporting alone does not require introducing a failing test into the suite.
7. Resolve only after verification, with fix commit/PR and regression references.
   If the fix is not committed yet, keep `in-progress`, record the local checks,
   and fill the immutable reference after committing. Retain resolved/dismissed
   files and index entries as history.

GitHub issue creation or synchronization is separate from writing local reports
and requires a user request or other explicit authorization. Links to existing
issues and PRs are welcome; local and GitHub IDs are independent.

## Review obligations

During implementation and review, apply the reporting threshold above. For each
qualifying finding, create or update a report and index entry, and include its
ID in the review handoff or PR. Finding a bug does not automatically authorize
an unrelated implementation change.

A reviewer allowed to edit the repository should write the report files.
In a read-only review or a review tool with a constrained output format, return
the finding in the permitted format and provide report text and a suggested
filename when possible. Otherwise flag that the implementing agent must persist
it. Do not claim a report was saved until it exists. The implementing agent
must save/update qualifying reports and the index when addressing the review.

Reviewers should check:

- Reproduction and evidence establish the claimed behavior and affected scope.
- Expected behavior cites a contract; uncertainty and suspected causes are clear.
- Existing reports were checked, and severity/status match the evidence.
- Regression criteria describe observable outcomes, not a preferred implementation.
- Resolutions link fixes and actual verification; report/index/overview agree.

These are contributor and agent obligations, not an automated CI gate. A PR
template prompts authors to link reports; it does not itself enforce creation.

## Format references

The report structure draws on [Mozilla's bug-writing guidelines](https://bugzilla.mozilla.org/page.cgi?id=bug-writing.html)
for reproducible evidence and [GitHub's issue-form examples](https://docs.github.com/en/communities/using-templates-to-encourage-useful-issues-and-pull-requests/syntax-for-issue-forms)
for expected/actual behavior and environment details. Numerical impact,
regression criteria, and resolution provenance are repository-specific additions.
