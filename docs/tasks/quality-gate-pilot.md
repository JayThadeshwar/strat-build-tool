# Pin quality tools and enforce the shared gate in CI

## Approved scope

This is the approved first pilot for the local Ralph queue. Complete development
tool provisioning and CI around the shared `scripts/quality.py` gate introduced
with the runner. Pin Black/Pylint intentionally through Poetry, make the shared
quality command convenient for contributors, and invoke the same policy in CI.
Start only after the runner branch is merged into the default branch so the
shared script is available there.

## Acceptance criteria

- Add appropriate pinned Black and Pylint development dependencies using Poetry
  and update `pyproject.toml` and `poetry.lock` together. Verify the tools work
  with the chosen development interpreter; do not raise the library's declared
  Python minimum or claim an untested supported-version matrix.
- Expose and document one contributor command for Poetry/Ruff/pytest, Black
  compatibility, and both strict Pylint scopes. Reuse `scripts/quality.py`;
  avoid a second implementation of the quality policy.
- CI runs that same gate with deterministic offline tests. Include all runtime
  and repository Python files, identical Pylint options, both scores strictly
  above 9.5 using unrounded values, and zero error/fatal diagnostics.
- Add meaningful tests for any changed gate behavior. Preserve existing
  regression assertions and independent expected values. Do not replace the
  suite with a reduced selection or weaken tools, scores, or scope to pass.
- Update setup, workflow, and limitation descriptions to reflect what has
  actually landed. Clearly separate successful local validation from unobserved
  remote CI results.
- Obtain the controller's complete checks and fresh read-only review before
  commit, ordinary push, and a copy-ready description using the PR template.

## Constraints

Follow [AGENTS.md](../../AGENTS.md) and [WORKFLOW.md](../WORKFLOW.md). Preserve
Poetry, Ruff formatting, the flat module layout, library APIs, backtesting
accounting, and numerical behavior. Do not add runtime side effects, live market
tests, automatic merging, deployment, or unrelated feature work. Leave any
dependency compatibility blocker explicit rather than silently narrowing the
declared library support contract.

The runner already supplies the shared quality script and the documented
temporary tool bootstrap. This pilot makes tool provisioning persistent and
adds contributor/CI integration; it must reuse that implementation.

## Context and verification

Read `scripts/quality.py`, its tests, `pyproject.toml`, `poetry.lock`,
[workflow validation](../WORKFLOW.md#validation), and
[test goals](../../tests/README.md). Check existing workflow files before adding
CI. Record dependency-resolution outcomes, targeted failing/passing behavior
tests, the full gate's commands/tool versions/scopes/scores, and review output.
Report remote CI as unobserved unless a run was actually inspected. A pushed
branch and copy-ready PR description are the pilot's publication target;
opening and merging the PR remain separate user actions. This task is queued
until the runner reaches the default branch and has not yet been run live.
