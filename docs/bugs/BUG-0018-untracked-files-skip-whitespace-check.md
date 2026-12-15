# BUG-0018: Untracked task files skip the whitespace gate

| Field | Value |
| --- | --- |
| ID | BUG-0018 |
| Status | resolved |
| Severity | moderate |
| Discovered | 2026-12-15 |
| Updated | 2026-12-15 |
| Component | Shared quality gate / Git whitespace scope |
| Tested revision | `c8f6789278a599d536bbf97d5f85562e340efe50` plus uncommitted runner on `feat-ralph-task-runner` |
| Affected revisions | New uncommitted quality command; no released/default-branch runner implicated |
| Discovery source | Independent review claim, confirmed with a real temporary Git repository |
| Related work | [BUG-0016](BUG-0016-source-failures-stop-as-infrastructure.md), classification of detected whitespace findings |

## Summary and impact

The whitespace gate checks `git diff --check HEAD`, which omits untracked task
files. A new Markdown file with trailing whitespace passes this gate until
staged. Severity is moderate: required final-tree evidence is incomplete for
new files. The reproduction establishes a false clean whitespace result, not
that another gate approved or published a defective task.

## Expected behavior and contract

[WORKFLOW.md](../WORKFLOW.md#validation) and its final checklist require checks
and inspection of the complete intended task tree, including new task files.
Whitespace validation must detect the same source defect whether its file is
untracked, staged, or modified after staging, without changing the user's index.

## Reproduction

On macOS, Python 3.11.4 and Git 2.41.0, create a temporary repository with a
committed `base.md`, then write `new.md` containing `new trailing space ` plus
a newline. `git diff --check HEAD` exits 0 while the file is untracked. After
`git add new.md`, that command exits 2 with `new.md:1: trailing whitespace.`

The tracked real-Git regression is
`test_whitespace_failure_is_repairable_without_staging` in
[test_quality_git.py](../../tests/test_quality_git.py):

```sh
poetry run pytest -q tests/test_quality_git.py tests/test_quality.py \
  -k 'whitespace_failure or real_collection'
```

Before implementation: **4 failed, 45 deselected**. The untracked case fails
because the whitespace report incorrectly passes; the other three failures
are classification evidence tracked in BUG-0016.

## Actual versus expected results

Observed: an untracked whitespace defect yields a passing whitespace record.
Expected: a failed record naming the file and offending line, with the file
remaining untracked and the caller's index unchanged.

## Evidence and cause

[run_checks](../../scripts/quality.py) initially delegates the complete
whitespace scope to `git diff --check HEAD`. That command covers tracked
changes only, although new files are included in the quality command's Python
scope and the controller's final-review contract.

## Suggested resolution

Implemented: retain tracked-file checking, enumerate nonignored untracked
paths with NUL delimiters, and check additions against `/dev/null` with Git's
`--no-index --check`. Keep child commands, raw exits and diagnostics in the
report, under the existing deadline, without staging or changing the index.

## Regression criteria

- [x] Untracked, staged, and unstaged whitespace defects fail the gate.
- [x] Validation preserves index state and ignores excluded generated files.
- [x] Inventory, timeout, fatal, and disappearing-file errors block validation.

## Resolution and verification

- Fix reference: [65ed8d18986731ada4dc3a4226707f52c72acb51](https://github.com/JayThadeshwar/strat-build-tool/commit/65ed8d18986731ada4dc3a4226707f52c72acb51).
- Regression tests: The named real-Git test plus clean/binary/ignored-file
  controls and `test_untracked_check_failure_keeps_infrastructure_evidence`.
- Checks performed: Real Git probe and focused pre-fix run reproduced the
  omission. After the fix, `poetry run pytest -q tests/test_quality.py
  tests/test_quality_git.py tests/test_ralph_infrastructure.py` produced **67
  passed**. Targeted Ruff lint/format and `git diff --check` passed;
  final verification passed; see the record below. Tests compare index bytes before and after validation.
- Remaining limitations: The reproduction does not establish remote publication
  or live reviewer behavior.
- Availability: Committed on `feat-ralph-task-runner`; not merged or released.
- Final verification: [2026-12-15 quality and review record](../plans/ralph-task-runner.md#verification)
  covers the committed fix, including 374 passing tests and both strict Pylint
  scopes. Historical reproduction results above remain unchanged.

## History

- 2026-12-15: Confirmed untracked-file omission before implementation and added
  a regression alongside tracked-file controls.
- 2026-12-15: Added nonmutating checks for untracked additions and verified
  source diagnostics, clean files, exclusions, and unavailable-check failures.
- 2026-12-15: Resolved at `65ed8d18986731ada4dc3a4226707f52c72acb51` after
  final quality gates and independent review; branch remains unmerged.
