# Task 2: Frequency-aware metrics

Status: user-selected Task 2 follows [Task 1](ohlcv-data-input.md).
The user authorized Ralph execution of the [task order](../tasks/library-queue.json).
The linked [task](../tasks/frequency-aware-metrics.md) retains the prerequisite
merge gate; completion requires controller evidence.

Local implementation follows this plan: factor validation and precedence live
in `metric_math.py`; portfolios use `attrs["analysis_settings"]` for the effective
factor, interval, and `annualization_legacy_default` boolean. Snapshot runs record
the same fields. Required and optional metrics and stake comparisons consume
that context. The focused TDD run passed 238 tests after observed red runs
(23 performance failures and 11 integration failures before implementation).
The existing unrecognized-interval accounting fixture now explicitly selects
252; its assertions are unchanged. Full gates, independent review, and
publication remain controller-owned and pending.

## Scope and preserved behavior

Replace hardcoded annualization factors with an explicit finite positive
`periods_per_year`. Preserve legacy 252 behavior when no factor or non-daily
context is supplied. Task 1's `DataMetadata.interval` is descriptive; an interval
or symbol alone cannot determine a market's sessions or trading year.

This task changes annualized metrics only. Preserve arithmetic annual return,
annual risk-free-rate subtraction, sample standard deviation, the initial zero
return observation, downside/zero-denominator rules, and finite-result checks.
Do not substitute CAGR, compound the risk-free rate, change allocation/execution,
resample prices, or infer a calendar. Total return, drawdown, equity, costs,
win ratio, and average trade return retain their existing meanings and values.

## Proposed configuration and propagation

These API details are proposed defaults within the accepted task scope:

- Add an optional `periods_per_year` setting to `TradingConfig` and keyword-only
  arguments to `Backtester` and `PerformanceAnalyzer`, preserving all existing
  positional calls. Use an omitted value distinct from explicit 252 so a known
  non-daily interval cannot silently receive the daily default.
- Resolve one effective factor: accept an explicit setting unless it conflicts
  with a recorded portfolio factor (see standalone analysis below);
  otherwise use 252 only for absent or documented daily interval context. Require
  an explicit factor for a declared non-daily or unrecognized interval. Recognize
  only a small documented daily vocabulary such as `1d`/`daily`; no frequency
  parser or automatic calendar selection is needed.
- Carry that factor through strategy metrics, grid analysis, and each stake
  comparison. Copy the factor and interval context with portfolio/run metadata
  and record them in snapshot JSON analysis settings, including whether 252 was
  a legacy default. Keep metric result columns and existing names unchanged.
- For standalone portfolio analysis, use an explicitly supplied factor, else
  the recorded portfolio factor, else the same daily/unknown default rule.
  Reject an explicit factor that conflicts with a recorded factor rather than
  silently producing a differently annualized replay. Resolve per call without
  mutating analyzer configuration or source metadata. Stake reconstruction must
  preserve this context when creating scenario frames.
- Add a keyword-only factor with legacy default 252 to
  `metric_math.calculate_required_metrics`. Reuse central factor validation from
  that domain in configuration and analysis; do not duplicate the metric math.
  Reject booleans, nonnumeric values, zero, negatives, NaN, and infinities.

`DataMetadata` stays descriptive; the factor is analysis configuration. Existing
exports without factor metadata keep the legacy daily assumption unless declared
non-daily. Saved settings permit reconstruction, without a new replay adapter.

## Calculations and documented assumptions

Let `P` be the selected periods per year and `r` the actual allocated returns.

| Metric | Preserved formula using P |
| --- | --- |
| Annual return | `mean(r) * P` |
| Volatility | Sample `std(r) * sqrt(P)`, or zero for fewer than two observations |
| Sharpe | `(annual_return - annual_risk_free_rate) / volatility`, or zero for a zero denominator |
| Sortino | Same annual excess return divided by sample standard deviation of negative returns times `sqrt(P)`; zero when fewer than two negatives or zero denominator |
| Calmar | Arithmetic annual return divided by absolute maximum drawdown; zero for zero drawdown |

Examples document explicit user assumptions, not automatic defaults:

| Input convention | Explicit P | Assumption |
| --- | --- | --- |
| Daily trading observations | 252 | 252 observations per trading year; also the legacy default |
| Daily calendar observations | 365 | 365 observations per year |
| Weekly observations | 52 | 52 observations per year |
| Five-minute US full-session bars | 19656 | 252 sessions times 78 five-minute bars per 390-minute session; excludes early closes and extended hours |

Regular intraday/weekly data can use the supplied factor without changing the
execution engine or 200-row loader minimum. Irregular sampling, elapsed-time
annualization, missing-session correction, calendar inference, holidays, and
resampling remain outside scope. Factor selection does not certify input
regularity; document that responsibility without adding unrelated validation.

## TDD and verification

Search all `252` use and call sites in `metric_math.py`, `performance.py`,
`base_strategy.py`, and `backtester.py`. Sortino annualizes separately; Calmar
calls the shared metric function. Update both optional paths and stake scenarios.
Start with [performance](../../tests/test_performance.py),
[grid](../../tests/test_backtester.py), and
[snapshot](../../tests/test_data_snapshot.py) tests.

| Acceptance case | Independent evidence |
| --- | --- |
| Default parity | Existing 252 assertions pass unchanged; explicit 252 matches omitted settings on legacy daily inputs in both exposure modes. |
| Four factors | For returns `[0, .1, -.1, -.2, .3]` and equity `[100, 110, 99, 79.2, 102.96]`, pin mean `.02`, sample variance `.037`, downside sample variance `.005`, total return `.0296`, drawdown `-.28`, and annual risk-free rate `.02`. Annual returns for P=252/365/52/19656 are 5.04/7.30/1.04/393.12. Independently assert volatility `sqrt(.037*P)`, Sharpe `(.02*P-.02)/sqrt(.037*P)`, Sortino `(.02*P-.02)/sqrt(.005*P)`, and Calmar `.02*P/.28`. Never use a production helper for expectations. |
| Propagation | A 200-row strategy/grid fixture uses one nondefault factor across direct strategy, analyzer, grid, and stake comparisons; verify independent numerical expectations and unchanged equity, allocation, fees, and result schema. |
| Source selection | Non-daily context without an explicit/recorded factor fails clearly; documented daily/absent context defaults to 252. Explicit factor, inherited portfolio factor, and conflicting factor cases follow the proposed precedence. |
| Boundaries | Reject bool, strings, zero, negative, NaN, and infinite factors. Positive fractional factors work. Retain one-row, zero variance, sparse downside, no-drawdown, and nonfinite-result handling. |
| Provenance | JSON round-trip preserves effective factor, interval, and explicit/default origin; reconstructing analysis from saved settings yields the same metrics. Input models, portfolios, analyzer configuration, and comparison inputs remain unchanged. |

Use TDD, focused checks, the complete [workflow](../WORKFLOW.md) gate, and fresh
read-only review. Update README, architecture, known issues, and test goals when
implemented. No live downloads/dependencies are needed; these tests are planned.
