## Change

Describe the concrete problem and resulting behavior. Explain numerical or API
compatibility changes when applicable.

## Validation

List commands and actual outcomes, including regression evidence and any checks
that were not run.

- TDD evidence for behavior changes: failing/passing commands and intended
  failure, or explain why this is documentation/formatting only.
- Poetry/Ruff/pytest/Black results and tool versions:
- Pylint runtime score / full Python score (both strictly >9.5), identical
  options/scopes, and zero error/fatal diagnostics:
- Fresh ephemeral read-only Codex review: command, reviewed scope/revision,
  findings addressed, and final review outcome:

## Workflow

Follow `docs/WORKFLOW.md`.

- [ ] Independent task started in a fresh session and relevant
  `<type>-<kebab-case-description>` branch; any limitations are stated.
- [ ] A suitable plan was reused or created for a large task, or no plan was
  needed for this small task.
- [ ] Existing utilities and call sites were searched; central functions are
  reused and any new helper is justified rather than duplicating existing logic.
- [ ] No existing assertions were deleted, skipped, or weakened to make tests
  pass; independent expected results and boundary coverage are preserved.
- [ ] Required checks and final-diff review passed before commit/push; no gate
  was weakened and no unrelated/generated files were included.

## Bug tracking

- Reports created, updated, or resolved: link `docs/bugs/BUG-NNNN-*.md`, or state
  that no qualifying defects were found. Follow `docs/bugs/README.md`.
- [ ] Significant findings from implementation/review have reports and matching
  index entries, including findings fixed in this PR.
- [ ] Resolved reports have fix references and verification evidence; unresolved
  findings and remaining limitations are identified.
