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
| BUG-0002 | [Strategy parameters overwrite calculated metrics](BUG-0002-parameter-metric-collision.md) | high | in-progress | Grid results | 2026-12-15 |

The initial collection contains one resolved reference example and one existing
finding reproduced on the recorded commit. It is not an exhaustive audit of
every limitation or a claim that other concerns are verified bugs.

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
