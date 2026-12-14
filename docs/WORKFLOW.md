# Agent development workflow

This is the mandatory workflow linked from [AGENTS.md](../AGENTS.md).
[CONTRIBUTING.md](../CONTRIBUTING.md) defines code and review standards. Current
user instructions control scope: local-only, review-only, or no-push requests
override the normal commit/push sequence.

## Start an independent task

Start a fresh agent session with no inherited previous-task conversation. Do
not resume or fork an old conversation, or copy its transcript into the new
session. Supply the current user request or task Markdown, acceptance criteria,
relevant repository paths, and necessary constraints. Repository instructions
and current-task evidence are expected context.

An agent cannot erase its active chat. If orchestration supports it, launch one
worker without inherited conversation and give it the current task. Otherwise,
report the limitation and continue only within the user's direction; do not
claim a reset or repeatedly restart. Follow-ups that refine the same task may
keep its session and branch. An independent second-pass review is a review of
that task, not another implementation task: it creates no branch and must not
launch its own reviewer.

Read the user request or task file, AGENTS.md, its required context documents,
the nearest implementation, and affected tests. Resolve conflicting or stale
task details before dependent work. Treat roadmap examples as proposals and
recheck linked issues when implementing them.

## Create the task branch

Inspect `git status --short`, including untracked files. Start from a clean
checkout or an isolated worktree; preserve unrelated edits and never reset,
discard, or stash someone else's work without authorization. Fetch `origin` and
identify its actual default branch; do not assume it is named `main`.

Create a new branch from the refreshed remote default branch, named
`<type>-<kebab-case-description>`. Examples: `feat-custom-data-input`,
`fix-entry-costs`, `patch-cli-message`, `docs-agent-workflow`,
`test-signal-timing`, `refactor-metric-validation`, or `chore-tooling`.
Use a relevant type and dashes, not `feat/name`. Use a dependent branch as the
base only when the task requires it, and record the dependency and reason.
Do not reuse a completed task's branch for independent work.

## Plan only when useful

A large task changes API, accounting, or data contracts; spans multiple
components; or has substantial risk or uncertainty. First check whether the
task already supplies a suitable current plan. Use or update that plan instead
of duplicating it. Otherwise, write `docs/plans/<task>.md` before implementation,
covering acceptance criteria, approach, compatibility risks, and verification.
Create the directory only when needed. Keep the plan current as evidence changes.

Small, clear tasks need no plan file, including routine documentation and
formatting changes. State their intended action briefly and proceed.

## Implement with test-driven development

Before adding a utility or helper, use `rg` to inspect existing definitions and
call sites. Reuse or extend the appropriate central function rather than
reimplementing the same contract. Keep shared logic in its owning domain module;
avoid parallel utility files or copied local helpers. If a new helper is needed,
explain why the existing functions do not fit. Reuse test fixtures and setup
helpers where appropriate, while keeping expected outcomes independent of the
production implementation under test.

For behavior changes, read [test goals](../tests/README.md) and use this cycle:

1. Add a deterministic offline test for the required behavior. Run it and verify
   that it fails for the intended reason, not an import or setup failure.
2. Make the smallest change that passes the test while preserving contracts.
3. Refactor where useful and rerun relevant tests, then the full required checks.

For a bug fix, the first test must reproduce the defect before the fix. Record
the failing and passing commands/outcomes. Mock provider calls; keep live-data
integration checks explicit. Documentation-only and formatting-only work needs
relevant validation, not artificial tests. Follow the
[bug-report workflow](bugs/README.md) for significant findings, including defects
fixed during this task. Preserve unrelated edits and update affected context
documents with the implementation.

Never delete, skip, or weaken existing assertions to make tests pass. This
includes adding skip/xfail markers, deselecting failing tests, relaxing numeric
tolerances, removing boundary cases, or replacing precise checks with weaker
expectations for that purpose. Fix the implementation; passing results obtained
by bypassing existing checks do not satisfy TDD or the validation gate.

## Validation

Run from the repository root. Poetry remains the dependency manager, Ruff the
formatter, and pytest the deterministic test runner:

```sh
poetry install --no-root --with dev
poetry check --lock
poetry run ruff check .
poetry run ruff format --check .
poetry run pytest
git diff --check
```

Use `poetry run ruff format .` when formatting is needed. Keep the 80-column
target and Python 3.9 syntax compatibility. Do not raise the declared minimum
Python version to accommodate development tools. Documentation-only changes
also need link/path and command checks; no new behavioral tests are required.
Record actual results, including separate strict expected failures if present.
The network-dependent `main.py` example is not a default test command.

### Black and Pylint gates

Black adds a compatibility check; it does not replace Ruff. Run Black with
`--check --workers=1 --line-length 80 --target-version py39` over all repository Python
files, including tests. Both formatter checks must pass. Resolve differences
without unrelated formatting churn or changing the configured formatter.

Run Pylint twice with identical options: once on every runtime Python file
(currently root modules and `strategies/`), then on every repository Python
file, including tests. Include newly added Python directories and untracked
task files; exclude only generated data, dependency environments, and caches.
Record the actual file lists, options, tool versions, and both scores.

Each Pylint score must be **strictly greater than 9.5/10**; exactly 9.5 fails.
Both runs must also have zero error or fatal diagnostics and no invocation
failure. `--fail-under=9.5` alone is insufficient because it accepts equality.
Use the unrounded JSON score. Warning/refactor exit bits alone do not fail this
policy when the strict score and diagnostic requirements pass; invocation or
JSON failures do. Do not shrink scope,
disable messages, alter scoring, add blanket suppressions, or weaken tests just
to pass. Explain legitimate narrow suppressions and review their necessity.

Black and Pylint are not declared in `pyproject.toml` or installed by the Poetry
setup above. Black 26.12.0 and Pylint 4.2.0 were validated in a temporary tool
installation using Python 3.11; do not assume `poetry run black` or
`poetry run pylint` exists.
Provision these pinned versions outside the repository using the project's
Python environment, with runtime dependencies visible to Pylint. Record the
bootstrap command and keep its artifacts out of commits. Adding persistent
development dependencies requires a separate intentional Poetry manifest and
lockfile change. The current isolated bootstrap is documented below.

This recipe installs tools in a temporary directory without changing Poetry's
environment or the manifest. Use a Python version capable of running these
development tools; that does not establish the library's supported matrix.
Installation may require network permission. Reuse this directory within the
task. The Python subprocesses see both the tools and project dependencies;
Poetry itself does not receive the temporary `PYTHONPATH`.

```sh
task_quality_tools="$(mktemp -d)"
poetry run python -m pip install --disable-pip-version-check --no-cache-dir \
  --target "$task_quality_tools" black==26.12.0 pylint==4.2.0
poetry run python - "$task_quality_tools" <<'PY'
import json
import os
from pathlib import Path
import subprocess
import sys

tool_dir = Path(sys.argv[1]).resolve()
env = os.environ.copy()
env["PYTHONPATH"] = os.pathsep.join([str(tool_dir), str(Path.cwd())])
env["BLACK_CACHE_DIR"] = str(tool_dir / "black-cache")
env["PYLINTHOME"] = str(tool_dir / "pylint-cache")
raw_paths = subprocess.check_output(
    ["git", "ls-files", "--cached", "--others", "--exclude-standard",
     "-z", "--", "*.py"]
)
all_files = sorted({
    os.fsdecode(path) for path in raw_paths.split(b"\0")
    if path and Path(os.fsdecode(path)).is_file()
})
runtime_files = [path for path in all_files if not path.startswith("tests/")]
for module in ("black", "pylint"):
    subprocess.run(
        [sys.executable, "-m", module, "--version"], env=env, check=True
    )
subprocess.run(
    [sys.executable, "-m", "black", "--check", "--workers=1",
     "--line-length=80", "--target-version=py39", *all_files],
    env=env, check=True,
)
options = [
    "--rcfile=/dev/null", "--max-line-length=80", "--py-version=3.9",
    "--persistent=n", "--reports=n", "--score=y", "--output-format=json2",
]
for scope, paths in (("runtime", runtime_files), ("all", all_files)):
    if not paths:
        raise SystemExit(f"Empty Pylint scope: {scope}")
    command = [sys.executable, "-m", "pylint", *options, *paths]
    print(scope, command, flush=True)
    result = subprocess.run(command, env=env, capture_output=True, text=True)
    print(result.stdout)
    print(result.stderr, file=sys.stderr)
    report = json.loads(result.stdout)
    stats = report["statistics"]
    counts = stats["messageTypeCount"]
    if (result.returncode < 0 or result.returncode & 35
            or not (stats["score"] > 9.5)
            or counts["error"] or counts["fatal"]):
        raise SystemExit(f"Pylint gate failed: {scope}")
    print(f"{scope} Pylint score: {stats['score']}")
PY
```

The bitmask `35` rejects Pylint fatal, error, and usage-error exit bits; warnings,
conventions, and refactors are assessed by the strict score. JSON parse/schema
errors also stop this recipe. Check the displayed file lists for scope accuracy;
the recipe classifies files outside `tests/` as runtime. Adjust that classification
if future test directories move, without excluding Python files from the full
run or using different Pylint options between scopes.

If any required tool, dependency, or gate is unavailable or fails, finish the
reviewable local work and report the precise blocker and evidence. Do not claim
the checklist passed, commit, or push until it is resolved or the user explicitly
changes the requirement. Existing baseline failures remain failures; do not
silently waive them or expand scope into unrelated repairs.

## Fresh second-pass review

Always review the diff yourself, including staged, unstaged, and untracked files.
A separate Codex review is optional for small, low-risk documentation, comment,
or formatting changes with no behavior, API, dependency, configuration, or test
assertion changes. State this exception in the handoff instead of claiming a
review passed. Relevant validation still applies. Assess risk, not just line
count; substantive changes still require the independent review. An explicit
user instruction can also waive the review for a particular task.

When required, run Codex after implementation and checks in a separate fresh
process with no resumed conversation. CLI 0.172.0 supports:

```sh
codex exec --ephemeral --sandbox read-only review --uncommitted
```

Parent options precede `review`. Ordinary CLI authentication/network access may
need host permission; keep the review's inner sandbox read-only. This target
covers staged, unstaged, and untracked changes. If the task also contains commits,
review the entire branch against its base in a separate call, replacing
`origin/main` with the actual
base:

```sh
codex exec --ephemeral --sandbox read-only review --base origin/main
```

Do not combine `--uncommitted`, `--base`, `--commit`, or a custom review prompt;
these selectors are mutually exclusive. Consult `codex exec review --help` for
the installed version. Make the current task acceptance criteria available in
the referenced task document and repository instructions. If a custom prompt
is necessary to supply current-task requirements, use it without a selector
and explicitly specify the base, all committed and uncommitted changes to
inspect, and the task/acceptance references. Supply concise task context, not
the implementation conversation or previous reviewer conclusions.

The reviewer checks the actual final diff against the task and repository
contracts, reports actionable findings with evidence, and makes no file edits.
It must search existing utilities and call sites to identify equivalent new
helpers or copied logic that should use a central implementation. It must also
inspect test changes for deleted, skipped, or weakened assertions, including
changes to tolerances, markers, and test selection. Independent expected values
must remain independent; deduplication must not make a test derive its expected
answer from the production function it is checking.
It must hand significant findings back for the implementing agent to persist
under the [bug-report workflow](bugs/README.md). It does not create branches,
run another review, commit, or push.

Read the review output: exit status 0 only means the process completed, not that
there were no findings. Resolve actionable findings, or document why evidence
shows a finding is inapplicable. Persist qualifying bug reports and update their
index. Rerun affected checks and a fresh review after changes so the final diff
is covered. Tool/auth failures or incomplete review output block completion.

`--ephemeral` prevents session-rollout persistence; it does not remove repository
instructions or local configuration. Freshness means a new invocation without
resumed conversation. See the official
[non-interactive mode documentation](https://learn.chatgpt.com/docs/non-interactive-mode)
and [AGENTS.md guidance](https://learn.chatgpt.com/docs/agent-configuration/agents-md).

## Commit, push, and hand off

Before committing, confirm:

- [ ] The task and acceptance criteria are met; any required plan is current.
- [ ] Behavior changes have failing-then-passing test evidence.
- [ ] Existing utilities were checked and reused; any new helper is justified.
- [ ] No existing assertions were deleted, skipped, or weakened to make tests
      pass, and expected outcomes remain independently verified.
- [ ] Poetry, Ruff, pytest, Black, and both strict Pylint gates passed.
- [ ] The fresh read-only review covers the final diff and findings are
      addressed, or the applicable small-change/user-directed exception is stated.
- [ ] Significant defects have reports/index entries and are named in the handoff.
- [ ] The full diff and untracked files contain only intended work, with no
      generated results, environment artifacts, credentials, or unrelated edits.

Once complete, ordinary commit and push are authorized by this workflow unless
the task says otherwise. Stage only intended files, make a focused descriptive
commit, and push the task branch with its upstream. Never force-push. If the
branch or files change afterward, repeat affected checks and the fresh review
when required before pushing further changes. Do not automatically merge,
deploy, or publish GitHub issues.

Report what changed, checks actually run, both Pylint scores, review outcome,
bug-report IDs, branch/commit, push status, and remaining limitations or blockers.
Whenever changes are committed and pushed, include a completed, copy-paste-ready
PR description in the final handoff using the
[PR template](../.github/pull_request_template.md), even if no PR was created.
Fill it with actual outcomes, check only verified items, and replace all template
instructions and placeholders. Use the same template when creating a PR.

## Suggested follow-ups

In separate scoped changes, consider pinning Black/Pylint through Poetry and
adding one check command plus CI that enforces both Pylint scopes and the strict
threshold. Preserve these gates when automating them. A short task template
could standardize acceptance criteria and make fresh-session handoffs easier;
it should not require a plan for every small task.
