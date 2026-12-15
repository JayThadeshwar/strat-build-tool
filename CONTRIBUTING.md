# Contributing

Build toward a reusable library that accepts user-defined data and strategies.
Keep current behavior understandable and reproducible while extending it. The
[roadmap](docs/ROADMAP.md) records future direction; the
[architecture](docs/ARCHITECTURE.md) describes what exists today.

Agents must follow [AGENTS.md](AGENTS.md) and the
[development workflow](docs/WORKFLOW.md): a fresh session and branch for each
independent task, planning only for large tasks, test-driven behavior changes,
and a fresh read-only second-pass review for substantive changes before
commit/push. Small, low-risk documentation changes may use the documented review
exception; self-review and relevant checks still apply. The workflow is
the source of truth for gate commands, scopes, provisioning, and completion rules.

## Setup and current checks

Install Poetry 2.1.3 and Python 3.11, then run from the repository root:

```sh
poetry env use python3.11
poetry install --no-root --with dev
poetry run python -m scripts.quality
```

The checkout is a collection of modules without a configured distributable
package. `--no-root` installs dependencies without attempting to install the
project itself. Commit intentional dependency changes in both `pyproject.toml`
and `poetry.lock`; do not regenerate the lockfile for unrelated changes.

The manifest declares Python `>=3.9`. This documentation was prepared using a
Python 3.11 environment. The supported Python matrix still needs reconciliation
with dependency requirements; do not infer compatibility from the manifest
alone. The starter's Python 3.12 pin does not change this project's requirement.

Black 26.12.0 and Pylint 4.2.0 are pinned in the development group with Python
`>=3.11` markers. Older interpreters omit those tools and cannot run the complete
gate. Use Python 3.11 for development and CI without inferring library support
on other versions. The [CI workflow](.github/workflows/quality.yml) runs the same
shared command on pull requests, pushes to `main`, and manual dispatch, and
saves its JSON evidence.
Remote CI success remains unobserved. Complete the separate review gate before
committing and pushing.
See [test goals](tests/README.md) for coverage, fixture design,
and the strict expected-failure policy. The README also has an offline example.

## Code conventions

Use the Google Python Style Guide as a baseline, with these project choices
taking precedence. Ruff enforces core Python checks and import ordering; review
still covers API design, type annotations, docstrings, and numerical correctness.

- Use `snake_case` for functions, variables, and modules, `CapWords` for classes,
  and `UPPER_CASE` for constants. Prefer descriptive domain names and explicit
  units, especially for money, returns, rates, and basis points.
- Use four spaces and an 80-column formatting target. Ruff is the formatter;
  do not manually churn existing code as part of documentation or unrelated work.
- Write UTF-8 files with LF endings and a final newline. Remove unintended trailing
  whitespace. Prefer explicit Markdown line breaks over trailing spaces.
- Prefer absolute module imports. Direct imports from `typing` or
  `collections.abc` are appropriate for type annotations. Keep annotation syntax
  compatible with the supported Python versions.
- Annotate function parameters and returns precisely. Document public APIs and
  non-obvious logic using Google-style `Args`, `Returns`, and `Raises` sections
  where useful. Explain side effects and DataFrame columns, index expectations,
  units, missing values, and timing assumptions.
- Separate calculations from file/network operations. Prefer explicit inputs and
  isolated runtime state; library imports should not configure application-wide
  logging or initiate work. Existing exceptions are recorded as follow-ups.
- Catch specific exceptions and preserve their causes when translating errors
  (`raise ... from exc`). Make partial failures visible to callers.

## Compatibility and correctness

Search existing utilities and call sites before adding helpers. Reuse or extend
the appropriate central implementation, keeping shared logic in its owning
module. Explain why a new helper is needed when a similar function already
exists. Reviewers must check the repository for equivalent implementations,
not just read the new function in isolation.

Changing existing input/output behavior is a contract change even if method names
stay the same. Preserve callers unless the task includes a contract change;
document intentional migration steps and provide regression tests. In particular,
check signal timing, exposure signs, transaction cost units, metric definitions,
result columns, and data normalization before changing them.

Strategy decisions must not use future observations. Tests for execution changes
should verify causality, costs, initial state, and position transitions. Tests for
walk-forward work should verify training/testing isolation; worse out-of-sample
performance is not a required outcome. Parallel execution should preserve results
and isolate state. Event-driven execution must preserve existing SMA/EMA callers
unless a breaking migration is explicitly part of the work.

The current engine has remaining execution-model and validation limitations. See
[known issues](docs/KNOWN_ISSUES.md) before treating existing numerical outputs as
the intended specification for new functionality.

## Testing and tooling

The shared command checks Poetry, Ruff, pytest, Git whitespace, Black, and both
Pylint scopes:

```sh
poetry run python -m scripts.quality
```

Use synthetic deterministic price series and pytest fixtures. Mock Yahoo Finance
calls, use temporary directories for output tests, and make live-data integration
checks opt-in. Cover relevant boundaries such as warm-up periods, empty data,
missing prices, zero volatility, and transaction costs. For a bug fix, reproduce
the failure before changing the implementation. For every behavior change, write
the failing test first, verify its intended failure, implement the smallest fix,
then refactor. Documentation/formatting changes do not need artificial tests.
Run focused checks first, then
the full suite and Ruff checks. Use `poetry run pytest -v` to see each goal by
name or `poetry run pytest tests/test_execution.py` for a focused check.

Ruff uses an 80-column target and Python 3.9 syntax compatibility with `E4`,
`E7`, `E9`, `F`, and `I` checks. Use `poetry run ruff format .` to format.
Pytest 8.x preserves compatibility with the declared Python minimum. Strict
configuration and marker validation catch misspelled settings; strict xfails
make an unexpectedly passing known-defect test fail until its marker is removed.
Only the expected assertion failure is tolerated, not arbitrary exceptions.

Never delete, skip, or weaken existing assertions to make tests pass. Do not
hide failures with skip/xfail markers, test deselection, wider tolerances, or
weaker expectations. Reuse test setup where useful, but keep expected results
independent of the production code under test. Do not blanket-ignore warnings;
document any narrowly scoped suppression. Black checks compatibility at line
length 80 and target `py39`; Ruff remains the formatter. Pylint must score above
9.5 on both runtime Python and all Python including tests, using identical
options, with no error/fatal diagnostics. Neither scope nor suppressions may be
changed just to pass. Poetry provisions Black/Pylint along with Ruff and pytest
on Python 3.11. The unchanged `scripts/quality.py` owns the policy for contributors,
CI, and the controller; do not duplicate its commands or score handling in CI.
See [validation](docs/WORKFLOW.md#validation) for evidence options. Strict type
checking remains future work.

## Review and handoff

- Complete the [workflow checklist](docs/WORKFLOW.md#commit-push-and-hand-off),
  including the fresh ephemeral `codex exec` read-only review when required, or
  record the applicable small-change/user-directed exception.
  Address findings and repeat checks/review after changes. An exit code of zero
  alone is not evidence of a clean review. Required gate failures block
  commit/push; report the blocker rather than silently waiving it.
- Apply the [bug-report workflow](docs/bugs/README.md) to significant defects
  found during implementation or review. Use the [template](docs/bugs/TEMPLATE.md),
  check for duplicates, and update the report and index together. Record findings
  even when fixed immediately; minor suggestions can remain review comments.
- Include report IDs in review/PR handoffs. Read-only reviewers must hand off
  qualifying findings for the implementing agent to persist. Close reports only
  with a fix reference and verification evidence; retain their history.
- Explain the problem and resulting behavior; link the relevant issue.
- For numerical or API changes, show a concrete input and before/after outcome.
- Flag swallowed exceptions, dropped records, and incomplete result sets that
  callers could mistake for success.
- Update affected tests and documentation together. Keep current capability
  descriptions separate from roadmap proposals.
- Inspect the full diff and untracked files for unrelated edits, generated output,
  or sensitive data. Record checks run and any checks blocked, with reasons.

The supplied Python starter informed these conventions. Its uv, Python 3.12,
and `src/` setup are not adopted. Black and Pylint supplement the existing
toolchain through the workflow above; no starter configuration is copied.
The available `skill-creator` skill may later package a repeated strategy-validation
workflow; repository instructions and deterministic tests are the starting point.
