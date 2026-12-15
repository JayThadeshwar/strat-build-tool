# Regression test goals

These tests protect observable behavior with deterministic synthetic inputs.
They do not download prices, depend on the current date, or evaluate whether a
strategy is profitable. Test names describe the contract and each test's
docstring states its goal. Arithmetic comments explain expected financial values.

## Run and inspect

```sh
poetry install --no-root --with dev
poetry run python -m scripts.quality
poetry run pytest -v
poetry run pytest --collect-only -q
poetry run pytest tests/test_execution.py
poetry run ruff check .
poetry run ruff format --check .
```

`-v` displays individual test names, while `--collect-only` lists goals without
running tests. Use Python 3.11 for the complete shared gate, as described in
[workflow validation](../docs/WORKFLOW.md#validation). Pytest discovers `tests/`
and adds the repository root to the
import path for the current flat module layout.

## Coverage and purpose

| File | Goal | Independent evidence |
| --- | --- | --- |
| `test_exposure.py` | Distinguish constant-fraction compounding from fixed cash PnL. | Literal equity paths verify 104.50 versus 105.00, proportional fees, zero stake, insufficient funding, bankruptcy, and source immutability. |
| `test_execution.py` | Preserve delayed exposure, entry/reversal/exit costs, and compounding; require loaded prices. | Prescribed signals isolate execution from indicators. A 10% rise/fall and 10-basis-point fee produce literal expected returns and a hand-computed ending value. |
| `test_strategies.py` | Protect SMA warm-up, EMA initialization, long/short/flat exposure, index alignment, and causality. | Rising, falling, and constant prices have predictable outcomes. Changing only future prices must leave earlier signals unchanged. |
| `test_event_strategy.py` | Protect independent interfaces and truthful explicit routing. | Signed target bounds, invalid scalars/enums, frozen nested decisions/configuration, callback-only strategies, explicit annotation namespace compatibility, unchanged SMA/EMA defaults, pre-load wrong-route failures, successful ON_BAR dispatch, failure isolation, and string mode/policy metadata with unchanged snapshot bytes/hash and per-grid configuration isolation. |
| `test_event_execution.py` | Protect next-open timing, fee-aware targets, causality and owned grid results. | Independent plan arithmetic for gap ownership, 100% post-fee equity, exact cash targets, short/reduction/reversal/flat, policies, zero equity/no-ops, immutable past state and future perturbation; mixed-grid failures, copies/journals, unchanged hashes/frequency, legacy metric rejection, and BUG-0019 invalid-bar rejection audit; native-command activation/cancellation audit, linked decisions, and missing-OHLC failure isolation from target-only grids. |
| `test_stop_lifecycle.py` | Validate typed protection and immutable lifecycle without native triggering. | Literal long105→99.75 and short100→105 prices; 10@100+10@120→110 average and104.5 relative rebase; unchanged absolute/KEEP_PRICE stops, partial reductions, zero-fill no-ops, delayed activation, replacement gaps, touch equality, cancellations, pre-fill guards, reversal attachments, frozen context and deterministic audit links. |
| `test_native_stops.py` | Exercise the canonical native-stop execution matrix. | Literal long/short touch/gap prices, both activation/rebase/conflict policies, fees, net additions/reductions, stop-only decisions, automatic rebases, reversal attachments, entry guards, protected OHLC atomic failures, final unexecuted stops, exact trigger boundaries and genuine deficits; BUG-0023 rejection origins. |
| `test_native_stop_grids.py` | Verify native stops through public grids and frozen snapshots. | Eight policy combinations, default policies, 52-period analysis, exact exported bytes/hash and serialized settings, isolated grids, failed-entry evidence, immutable past context and future-data causality. |
| `test_mean_reversion_strategy.py` | Verify the worked long-only strategy without duplicating engine accounting. | Warm-up/current-close SMA, eviction and exact threshold/mean equality; entry98 resolves93.1; next-open mean exit101, intrabar/gap stops, single per-fill fees, stale-target clearing/fresh re-entry, unchanged stop identity with automatic additions, both target types, funding rejection, final unfilled exit, causal history and repeated/grid isolation with public policies. |
| `test_mean_reversion_example.py` | Execute the documented offline module without downloads or exports. | At least200 valid synthetic OHLC rows, configuration/summary, mean exit and both stop cases in audit output, parent IDs and fees, empty output directory. |
| `test_event_protection.py` | Preserve isolated fake-hook ordering alongside separate native-stop acceptance tests. | Literal fills/fees distinguish STOP_FIRST/TARGET_FIRST; close/reversal invalidation, intrabar after opening, target cancellation, no automatic re-entry and fresh decisions delayed to next open. |
| `test_trading_ledger.py` | Protect immutable runtime state, averaged net fills and audit causality. | The plan’s 3000/110/3400 example; independent long/short fractional scale-in/out, close/reversal and fee arithmetic; reconciliation, exact no-ops, invalid fills/marks and atomic failures; frozen nested context/records, deterministic IDs, linked reversals, retained snapshots, bounded snapshot history, and runtime callback type resolution. |
| `test_performance.py` | Protect documented return, risk, drawdown, and optional-metric definitions; handle flat portfolios and invalid requests. | A five-row portfolio has independently calculated mean, sample variance, peak drawdown, and position-change returns. Partial/zero allocation cases verify consistent compounding and pure stake comparisons. |
| `test_frequency.py` | Propagate explicit annualization and preserve accounting/provenance. | 200-row fee/equity examples in both modes, legacy/explicit 252 parity, non-daily rejection, exact CSV bytes/hash, and JSON settings replay. |
| `test_data_loading.py` | Protect inputs, missing-OHL warnings, frozen models, validation boundaries, explicit adjusted prices, and provider normalization/errors. | Tests exercise 199/200 rows and missing values below, at, and above 5%; fake responses cover flat/MultiIndex columns and verify `auto_adjust=True`. |
| `test_cli.py` | Select exposure mode, expose truthful exit status, and save one input snapshot. | Offline fakes cover full/partial/failed grids, result and snapshot export errors, real `__main__` exit codes, help, mode forwarding, and snapshot paths/hash reporting. |
| `test_backtester.py` | Preserve parameter forwarding, ranking, failure reports, accounting integration, and CSV exports. | Controlled portfolios supply independent expectations; partial/all-failed grids preserve failure details; exports use temporary directories. |
| `test_dataframe_input.py` | Protect supplied-data precedence, identity, full-column snapshots, and scalar isolation. | Literal custom signals/equity, dtype equality, constructor/run mutation, legacy overrides, cache retries, fake OHLCV providers, exact bytes/hash, and ordinary CSV replay. |
| `test_bars.py` | Protect lazy immutable bar conversion. | Partial construction counts, precise timezone/nanosecond labels, integer/boolean/missing extras, optional fields, malformed values, frozen fields/read-only mappings, and source isolation. |
| `test_data_snapshot.py` | Preserve shared acquisition, per-strategy isolation, explicit refresh, and reproducibility artifacts. | Provider call counts protect cache behavior; mutation cases protect copies; exported metadata/hash match exact saved bytes. |
| `test_quality.py` | Enforce the shared quality policy and retain check evidence. | Literal score boundaries, diagnostic/exit mismatches, scope lists, identical options, failures, and deadlines exercise fake subprocess outputs; a real pytest collection error checks repair classification. |
| `test_quality_git.py` | Check whitespace across new and tracked task files without staging changes. | Real temporary Git repositories verify untracked/staged/unstaged defects, clean/binary/ignored files, unchanged index bytes, and inventory/timeout/fatal/disappearing-file failures. |
| `test_ralph_state.py` | Preserve queue approval and bounded retries. | Literal attempt counts and blockers verify normal/style limits, stop behavior, and approved Markdown snapshots with dependency validation. |
| `test_ralph_process.py` | Require truthful subprocess and agent results. | Controlled child processes, malformed responses, and literal review prose verify logs, timeout interruption, typed output, fresh read-only review/assessment calls, and retention of findings. |
| `test_ralph_policy.py` | Enforce scope, evidence, and concurrency boundaries. | Independent malformed reports, rejected style changes, scope-assessment responses, and a real lock verify fail-closed decisions and the three-amendment queue limit. |
| `test_ralph_blockers.py` | Distinguish new failures from consecutive surviving blockers. | Explicit pytest/Pylint/Black diagnostics verify A-to-B-to-A progress, common-issue stops, stable identities across timing/location changes, and fallback-output differences. |
| `test_ralph_integration.py` | Preserve final-tree validation and truthful publication across real Git operations. | Seven offline cases use temporary bare remotes/worktrees with deterministic model/check fakes to verify success, check/review failure, interrupted-push retry, changed files, merge waits, and commit-hook mutation rejection. |
| `test_ralph_recovery.py` | Publish the verified commit/ref and recover interrupted commits or report persistence. | Eight real-Git cases require literal repaired content, matching remote refs/trees, clean worktrees, parent recovery, branch-switching hook rejection, and write/replace failure retry without duplicate commits, pushes, or implementation attempts. |
| `test_ralph_context.py` | Preserve task-scoped clarifications through implementation, formal review, and assessment. | Literal current/prior/untagged markers verify that each prompt retains only its own clarification, including an explicit JSON-to-CSV requirement change. |
| `test_ralph_signals.py` | Stop active workers on catchable termination and reject automatic restart after an uncatchable kill. | Real controller/worker subprocesses receive SIGTERM or SIGKILL; literal process-liveness and queue-state assertions verify cleanup and the explicit-resume boundary. |
| `test_ralph_verification.py` | Resume pending checks/review for unchanged candidates without spending implementation budget. | Normal-attempt-five, style-review, and quality interruptions assert exactly one implementation call and preserved normal/style counters. |
| `test_ralph_infrastructure.py` | Stop unavailable tools or malformed evidence without authorizing source repair. | Explicit infrastructure payloads require one attempt and a saved report; Pylint-score/assertion/collection/whitespace failures remain repairable, and source exit 2 clears pending verification for another implementation attempt. |

Development-controller tests are separate from backtesting regressions. They do
not establish live Codex authentication, remote-push success, or remote CI
results. Record live checks separately when performed.

## Accounting regressions

Event sizing regressions cover [BUG-0020](../docs/bugs/BUG-0020-zero-target-residual-holdings.md)
and [BUG-0021](../docs/bugs/BUG-0021-affordable-cash-target-rejected.md):
changing-price zero targets close exact units, clear basis and invalidate fake
old-side protection under both conflict policies, for long/short holdings with
and without fees. A 500 short at 7.77 loses 500 when price doubles to 15.54;
both signed 500 cash targets remain funded. An extra 1e-8 notional still rejects,
as do unfunded exit fees and a tiny account requesting twice its equity.
The 515-capital, 100-bps short example ends flat at exactly zero equity after
5 entry fee, 500 loss and 10 exit fee, for both zero-target types. Engine and
direct ledger tests cover cancellation roundoff, retained positive cash and
atomic rejection of real deficits at ordinary and 1e-12-scaled account sizes.
These expectations are independent of production sizing calculations.

The original expected-failure tests now run as ordinary passing regressions.
They protect starting capital, first long/short entry fees, nonmutating stake
comparisons, and finite sparse-downside metrics. New cases check partial and zero
allocations, consistent equity and metrics, invalid funding and portfolio inputs,
and parity between the strategy and analyzer metric paths.

Unsigned (`uint8`) signal regressions isolate entry and exit costs with flat
prices in both exposure modes, at full and half allocation. Hand-computed
equity paths ensure closing a long position charges one unit of turnover,
without unsigned subtraction wrapping to 255. Original signals remain intact.

Default proportional exposure uses a constant fraction of current equity: with starting capital 100 and
stake 50, market moves of +20% then -10% produce returns of +10% and -5%, ending
at 104.50 before costs. The integration tests verify these literal outcomes,
including total return and drawdown, rather than comparing two implementations
that could share the same error. Fixed cash exposure instead earns cash PnL
from the unchanged stake: the same 100/50 example ends at 105. Tests distinguish
the modes, verify source/target reconstruction for comparisons, and reject
fixed cash exposure that exceeds prior equity.

The first portfolio row is a zero-return starting observation and is included
in arithmetic annualization (legacy default 252). Frequency tests pin annual
returns for 252/365/52/19656 and fractional factors using independent sample
variance .037 and downside variance .005. They cover invalid factors, daily
vocabulary, recorded-factor precedence/conflicts, per-call purity, nondefault
small-sample conventions, and overflow rejection. Undefined sample
volatility (fewer than two observations) and ratios with zero denominators
return zero. Sparse Sortino uses this same rule for negative observations.
Tests verify the agreed conventions; they do not claim those ratios are
statistically informative for short samples.

Strict xfail support remains configured for future explicitly documented defects;
it is not needed for these resolved cases. Never add an expected-failure marker
merely to make a newly introduced regression pass. See
[known issues](../docs/KNOWN_ISSUES.md) for remaining limitations.

## Run and data regressions

Partial success is not CLI success: both requested grids and their exports must
complete for exit 0. Tests exercise partial and complete failures, export errors,
and the real script entry point without network calls. Successful subsets remain
available, and snapshot export runs exactly once after both grids.

[BUG-0002](../docs/bugs/BUG-0002-parameter-metric-collision.md) regressions reject
parameters that collide with any calculated metric, including volatility and
requested optional metrics. All-failed and mixed grids verify failure counts,
unique columns, independently calculated returns/ranking, CSV exports, and
snapshot failure metadata. A rejected first entry must not hide valid parameter
columns. Unrequested optional metric names remain usable as custom parameters.

Cache tests use explicit fake prices to verify one acquisition across multiple
grids, fresh copies per strategy, cached failures, explicit refresh/key changes,
and metadata matching the saved CSV's SHA-256. Loader tests assert adjusted-price
requests rather than assuming the provider's current default. These tests do
not require Yahoo availability or assume future downloads are immutable.

## Adding a test

Never delete, skip, or weaken existing assertions to make tests pass. Do not
use skip/xfail markers, deselect tests, relax tolerances, drop boundary cases,
or replace precise expectations to hide a failure. Fix the implementation.
Reuse existing fixtures and setup helpers where appropriate, but do not use a
production utility to compute the expected result for that same utility.

1. Name the observable behavior and state why it matters in the docstring.
2. Arrange the smallest deterministic inputs that exercise it. Use explicit dates
   and literal prices; avoid random or live market data.
3. Compute expectations independently of the method under test. Prefer literal
   expected values with a short explanation and `pytest.approx` for floating point.
4. Include a relevant boundary or failure case. Assert outputs and meaningful
   effects rather than private implementation details.
5. Use `tmp_path` for files. The autouse fixture blocks `yf.download` with a pytest
   failure; provider tests must replace it with an explicit fake. This guard
   targets the current provider entry point, not every possible network API.
6. Run the focused test, the complete suite, and Ruff checks before handoff.

Update this description and the linked known issues when their behavior changes.
