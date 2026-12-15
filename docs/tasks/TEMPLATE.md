# Task title

## Approved scope

Describe the concrete problem, requested behavior, and affected components.
Record the approval context. Queue inclusion confirms the operator selected this
task; do not infer approval from a roadmap suggestion alone.

## Acceptance criteria

- State observable outcomes with independent evidence and boundary cases.
- Describe required documentation and verification, including any live check
  that is explicitly necessary beyond the default offline suite.

## Constraints

- Follow [AGENTS.md](../../AGENTS.md) and [WORKFLOW.md](../WORKFLOW.md).
- Preserve unrelated edits and existing contracts unless this task explicitly
  authorizes a named change.
- Specify exclusions, compatibility requirements, and dependency PRs here.
- The controller owns validation, review, commit, push, and completed
  PR-description preparation. Implementation agents must leave reviewable
  changes and truthful evidence.

## Context

Link the relevant implementation, tests, issue, and existing plan if needed.
Use repository-relative paths. Do not paste previous-agent transcripts or
credentials. Large tasks need a current plan; small tasks do not need one merely
because this template is used.

## Verification

Name focused regression checks and independent expected outcomes. The complete
workflow gate still applies. Report actual failing/passing TDD evidence, any
unrun checks and why, and significant bug-report IDs.
