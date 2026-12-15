# Working in this repository

This project is evolving into a reusable Python backtesting library. Users bring
their own data and strategies; the framework provides simulation and analysis.
Production trading is a future direction, not a current capability.

## Mandatory task workflow

Follow [WORKFLOW.md](docs/WORKFLOW.md) for every implementation task:

1. Start each independent task in a fresh session without previous-task
   conversation. Read the current user request or task Markdown and repository
   instructions. Report session-reset limitations honestly; do not restart in a
   loop. Follow-ups within the same task may keep the session and branch.
2. Create a new `<type>-<kebab-case-description>` branch from the refreshed
   default branch, preserving unrelated work. Use dashes, not slashes.
3. Reuse a suitable current plan. Write a plan only for a large task; simple
   changes do not need one. Use test-driven development for behavior changes.
4. Complete the workflow checks: Poetry/Ruff/pytest, Black compatibility, and
   Pylint scores strictly above 9.5 for both runtime and all Python files, with
   identical options and no error/fatal diagnostics. Do not weaken the gate.
5. Run a fresh ephemeral `codex exec` read-only review for substantive changes.
   Small, low-risk documentation changes may use the workflow's review exception;
   self-review and relevant checks still apply. Address findings, then commit and
   push only when the applicable checklist passes. Never force-push.
6. After committing and pushing, include a completed, copy-paste-ready PR
   description in the final handoff using the
   [PR template](.github/pull_request_template.md), even if no PR was created.
   Report actual outcomes, check only verified items, and replace all template
   instructions and placeholders.

Read-only reviews do not create branches or launch another review. When a review
is required, tool or auth failures block that gate; finish reviewable local work
and report the blocker.
The workflow gives exact scopes, bootstrap requirements, and review commands.
Use [Ralph](docs/RALPH.md) only when the user explicitly requests a Ralph run.
Otherwise, perform the task directly under WORKFLOW.md; task or plan approval
alone does not authorize starting Ralph. For a requested run, use the
[task template](docs/tasks/TEMPLATE.md). Queue automation preserves these gates.

## Read first

- [README](README.md): setup, examples, and current capabilities.
- [Architecture](docs/ARCHITECTURE.md): implementation and data contracts.
- [Contributing](CONTRIBUTING.md): development and review standards.
- [Known issues](docs/KNOWN_ISSUES.md): limitations and engineering follow-ups.
- [Bug reports](docs/bugs/README.md): significant defects, evidence, and status.
- [Roadmap](docs/ROADMAP.md): project vision and linked GitHub proposals.

Read the nearest implementation and any affected tests before changing behavior.
Source code establishes current behavior; roadmap examples describe proposals.
Recheck linked issues when implementing them rather than treating this snapshot
as a complete feature specification.

## Repository map and commands

The current checkout uses top-level modules, not a `src/` package:

- `base_strategy.py`: configuration, data loading, execution, strategy metrics.
- `strategies/`: SMA and EMA strategy implementations.
- `backtester.py`: sequential grids, shared price cache, failure reports, and
  results/snapshot exports.
- `performance.py`: portfolio analysis, stake comparisons, and optional metrics.
- `metric_math.py`: shared validation and required metric calculations.
- `exposure.py`: shared proportional/fixed-cash accounting for execution and
  stake comparisons.
- `main.py`: network-dependent example and console reporting.

Run commands from the repository root:

```sh
poetry install --no-root --with dev
poetry run python -m scripts.quality
```

Installation may require network access. Use the README's synthetic-data example
for offline validation. `poetry run python main.py` downloads market data and
writes results plus snapshot CSV/JSON; it is an integration example, not a
default test command. Exit 0 requires every requested run and export to succeed;
partial failure exits 1 and invalid arguments exit 2.

Use Python 3.11 for development: the pinned Black/Pylint tools require Python
`>=3.11` and are omitted on older interpreters. The shared command runs all
automated checks, including both strict Pylint scopes. See
[workflow validation](docs/WORKFLOW.md#validation) for provisioning and the
separate independent review. Poetry manages dependencies; Ruff remains the
formatter.
Read [test goals](tests/README.md) before extending the deterministic suite.
If a documented defect requires a strict expected-failure test, report it
separately from passes and remove its marker alongside the verified fix.
Python `>=3.9` is the declared requirement; verify dependency compatibility before
claiming a supported version matrix. Do not raise the minimum incidentally.

## Change rules

- Keep changes focused on the requested task. Preserve unrelated user edits.
- Before adding a helper, search existing functions, utilities, and call sites
  with `rg`. Reuse or extend the appropriate central implementation instead of
  copying logic or creating equivalent helpers. Keep shared behavior in its
  owning domain module, such as `metric_math.py` or `exposure.py`; explain why
  a new helper is necessary when an existing one appears similar.
- Preserve existing callers, result columns, numerical behavior, and units unless
  changing that contract is part of the task. Explain intentional differences
  with a concrete before/after example and regression coverage.
- Signals currently mean long (`1`), short (`-1`), or flat (`0`). Execution shifts
  them by one row. Do not interpret `-1` as merely closing a long position.
- Apply stake allocation once during execution. Both metric paths use
  `metric_math.py` and consume actual portfolio returns without rescaling.
  Default to `exposure_mode="proportional"`; `fixed_cash` is an explicit
  alternative. Preserve initial cash, entry costs, and mode metadata. Fixed-cash
  runs reject insufficient equity instead of silently borrowing or reducing
  the configured notional.
  Known limitations must not become undocumented behavior changes.
- Preserve the shared snapshot boundary: acquire once per backtester request,
  copy data/configuration for each strategy, and use explicit refresh for retry.
  Custom grid loaders must accept `price_data=` and `ticker=`. Keep failure
  attributes and CLI exit codes truthful when changing orchestration.
- Yahoo inputs explicitly use `auto_adjust=True` and adjusted `Close`; document
  price-basis changes and their numerical consequences. Preserve exact snapshot
  bytes, hashes, and settings metadata when changing reproducibility outputs.
- Keep transformations separate from network and file operations. Avoid adding
  global side effects or shared mutable runtime state to library APIs.
- Use Poetry for dependency changes and update its lockfile together with the
  manifest. Do not migrate tooling or package layout during unrelated work.
- Keep generated results, local data, credentials, and environment artifacts out
  of commits. Inspect untracked files as well as the diff.
- Update the relevant context documents when changing an API, architecture,
  command, limitation, or implemented roadmap capability. Avoid duplicating
  specifications across documents.

## Python and review conventions

Use Google-style naming and public API docstrings, precise parameter and return
annotations, four-space indentation, and an 80-column formatting target. Follow
the detailed conventions in [CONTRIBUTING.md](CONTRIBUTING.md). Ruff remains the
formatter; Black is an additional compatibility check and Pylint a quality gate,
as specified in [WORKFLOW.md](docs/WORKFLOW.md). Do not migrate tooling.

For behavior changes, use deterministic offline tests with meaningful boundary
cases. Reproduce a bug with a regression test before fixing it. Mock data-provider
calls; keep network integration checks explicit. Never delete, skip, or weaken
existing assertions to make tests pass. Do not bypass them with skip/xfail
markers, test deselection, broader tolerances, or weaker expected results.
Fix the implementation and retain independent expected values. Do not
blanket-ignore warnings; explain narrowly scoped suppressions.

Review silent contract changes and swallowed errors or dropped results. Give a
concrete input, expected outcome, observed outcome, and useful regression test.
Summarize what changed, checks actually run, and remaining limitations. State
which checks could not run and why.

## Significant bugs found during implementation or review

Follow the [bug-report workflow](docs/bugs/README.md) and use its
[template](docs/bugs/TEMPLATE.md) for defects materially affecting the library's
core behavior or supported workflows. Search existing reports first. Create or
update a report and its index entry even if the defect is fixed in the same task;
include its ID in the handoff. Keep suspected causes separate from verified
evidence and record the tested revision. Do not promote feature requests or
documented limitations to confirmed bugs without a violated contract.

When review permissions or output constraints prevent file edits, report the
finding in the permitted format and supply report text/filename when possible;
otherwise flag the required report for the implementing agent. That agent must
persist qualifying findings when addressing the review. Never claim a file was
created in a read-only review. Resolving a report requires a fix reference and
verification; retain resolved reports. This rule authorizes local documentation,
not unrelated fixes or automatic publication of GitHub issues.

## Code Review Rules

Read [WORKFLOW.md](docs/WORKFLOW.md) and the current task/plan. Review correctness,
regressions, public/data/accounting contracts, and evidence for the style and
quality gates. Inspect the actual full task diff, including relevant untracked
files. Give concrete, actionable findings with expected and observed behavior.
Search the repository for equivalent utilities before accepting new helpers;
flag duplicated logic that should reuse a central function. Inspect test diffs
for deleted, skipped, or weakened assertions and reject changes made merely to
make tests pass. Reusing production code to calculate its own expected test
result is not a substitute for independent verification.
The independent reviewer is read-only: do not edit files, create branches,
launch another review, commit, or push. Hand significant findings back for the
implementing agent to persist using the bug-report workflow above.
