# Contributing

Build toward a reusable library that accepts user-defined data and strategies.
Keep current behavior understandable and reproducible while extending it. The
[roadmap](docs/ROADMAP.md) records future direction; the
[architecture](docs/ARCHITECTURE.md) describes what exists today.

## Setup and current checks

Install Poetry, then run from the repository root:

```sh
poetry install --no-root --with dev
poetry check --lock
git diff --check
```

The checkout is a collection of modules without a configured distributable
package. `--no-root` installs dependencies without attempting to install the
project itself. Commit intentional dependency changes in both `pyproject.toml`
and `poetry.lock`; do not regenerate the lockfile for unrelated changes.

The manifest declares Python `>=3.9`. This documentation was prepared using a
Python 3.11 environment. The supported Python matrix still needs reconciliation
with dependency requirements; do not infer compatibility from the manifest
alone. The starter's Python 3.12 pin does not change this project's requirement.

Ruff and pytest are configured; CI is still follow-up work. Run the checks below
for code changes. See [test goals](tests/README.md) for coverage, fixture design,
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

Poetry, Ruff, and pytest are the configured toolchain. Run:

```sh
poetry run ruff check .
poetry run ruff format --check .
poetry run pytest
```

Use synthetic deterministic price series and pytest fixtures. Mock Yahoo Finance
calls, use temporary directories for output tests, and make live-data integration
checks opt-in. Cover relevant boundaries such as warm-up periods, empty data,
missing prices, zero volatility, and transaction costs. For a bug fix, reproduce
the failure before changing the implementation. Run focused checks first, then
the full suite and Ruff checks. Use `poetry run pytest -v` to see each goal by
name or `poetry run pytest tests/test_execution.py` for a focused check.

Ruff uses an 80-column target and Python 3.9 syntax compatibility with `E4`,
`E7`, `E9`, `F`, and `I` checks. Use `poetry run ruff format .` to format.
Pytest 8.x preserves compatibility with the declared Python minimum. Strict
configuration and marker validation catch misspelled settings; strict xfails
make an unexpectedly passing known-defect test fail until its marker is removed.
Only the expected assertion failure is tolerated, not arbitrary exceptions.

Do not weaken checks, remove failing tests, or blanket-ignore warnings. Document
any narrowly scoped suppression. Strict type checking, a single check command,
and CI are follow-up proposals; no mypy, Makefile, or CI behavior is implied here.

## Review and handoff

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

The supplied Python starter informed these conventions. Its uv, Black, Pylint,
Python 3.12, and `src/` setup are not adopted. No starter configuration is copied.
The available `skill-creator` skill may later package a repeated strategy-validation
workflow; repository instructions and deterministic tests are the starting point.
