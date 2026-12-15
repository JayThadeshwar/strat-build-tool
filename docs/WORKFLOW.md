# Agent development workflow

This is the mandatory workflow linked from [AGENTS.md](../AGENTS.md).
[CONTRIBUTING.md](../CONTRIBUTING.md) defines code and review standards. Current
user instructions control scope: local-only, review-only, or no-push requests
override the normal commit/push sequence.

[Ralph](RALPH.md) can run an approved local Markdown task queue through this
workflow only when the user explicitly requests a Ralph run. Task, plan or
queue approval alone does not authorize launching the controller. Otherwise,
perform the work directly under this workflow. User instructions to continue
in the current session or branch override the corresponding defaults below.
Ralph owns validation and publication, uses fresh ephemeral agents, and
applies bounded attempts, time, and scope amendments. Its operator guide and
[task template](tasks/TEMPLATE.md) define queue usage without changing this
policy. Ralph reviews every queued task; the small-change exception below still
applies to work outside that controller.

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
poetry run python -m scripts.quality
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
(all non-test Python files, including root modules, `strategies/`, and
`scripts/`), then on every repository Python file, including tests.
Include newly added Python directories and untracked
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

Poetry pins Black 26.12.0 and Pylint 4.2.0 in the development group. Both
releases require Python 3.11 or newer; their `python = ">=3.11"` markers leave
the library's declared Python `>=3.9` minimum unchanged. Use Python 3.11 for
contributor setup and CI. Older interpreters omit these tools and cannot run
the complete gate. No supported library version matrix is established by this
single development interpreter.

```sh
poetry env use python3.11
poetry install --no-root --with dev
poetry run python -m scripts.quality --json-output /tmp/strat-build-quality.json
```

Installation may require network access. The normal contributor command no
longer needs an isolated tool bootstrap or `--tools-dir`. That existing option
remains available for externally provisioned Black/Pylint installations; it is
not used by CI. Keep temporary tools and evidence outside tracked files.

The shared `scripts/quality.py` command runs the Poetry lock check, Ruff lint
and format checks, pytest, Git whitespace checks, Black, and both Pylint scopes.
It does not install tools. `--repo PATH` selects the checked repository;
`--timeout SECONDS` supplies one total subprocess budget (default 600 seconds).
The default repository is the current working directory. Exit 0 means all checks
passed, 1 means a failed gate, and 2 means invalid command arguments.

`--json-output PATH` saves commands, actual file lists, tool versions, outputs,
Pylint scores, and failure names, then prints a concise result. Without it the
command prints the complete JSON report. Store reports outside tracked files.
The script excludes tests from the runtime scope, includes them in the full
scope, and uses identical Pylint options. Review file lists for scope accuracy
when adding new directories. Invocation or malformed JSON failures block the
check just like missing tools; warning/refactor exit bits alone do not fail a
Pylint scope whose strict score and error/fatal checks pass.
Black/Pylint use the selected repository's interpreter from
`poetry env info --executable`, keeping its project dependencies visible even
when a controller invokes the script from another checkout.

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

## Continuous integration

[Quality CI](../.github/workflows/quality.yml) installs Poetry 2.1.3 and the
locked development dependencies on Ubuntu 24.04 with Python 3.11. Pull requests,
pushes to `main`, and manual dispatch run `poetry run python -m scripts.quality`
and upload its complete JSON report, including failed checks. The job uses the
script's unchanged policy and exit status; there is no second score parser,
reduced test selection, or CI-only suppression. The tests use deterministic
offline inputs; dependency installation still uses the network.

Feature-branch pushes run CI through an open pull request; they do not trigger
a separate push run. Pushes to `main` retain validation after a merge.

Remote CI results remain unobserved until an actual run is inspected. Local
checks do not establish remote success. CI does not launch the independent
Codex review, commit, push, merge, or deploy; those workflow obligations remain
with the contributor or controller. The [pilot](tasks/quality-gate-pilot.md)
scopes this integration. Distribution and strict type checking remain separate
follow-ups.
