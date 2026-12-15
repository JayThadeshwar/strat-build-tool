# Issue #6 Task 3: next-open event execution and explicit routing

## Approved scope

Implement the [canonical plan](../plans/event-driven-execution.md)'s event loop
using Tasks1–2, delivering usable ON_BAR dispatch through run_backtest with
observable per-run portfolios/journals. User approved stacked branches without
merge waits. Minimal fee-aware sizing and dispatch are included because the
loop otherwise cannot execute meaningful runs; full native stops remain later.

## Acceptance criteria

- Completed-bar decisions execute only at next open. Full future snapshot stays
  engine-owned; supported history contains only delivered observations.
- Both typed targets and rebalance policies obey plan. None preserves active
  instruction; explicit repeated targets rebalance under ON_DECISION.
- Percentage sizing uses post-fee equity; cash targets retain exact notional
  and reject insufficient funds. No stake multiplier, borrowing/clipping or
  double fees. Validate negative targets, zero equity and no-op boundaries.
- Correct overnight/intrabar ownership, initial capital observation and final
  marked open positions. Last unfilled decisions are explicit journal records.
- Validate event open/close and timestamp requirements without tightening legacy
  inputs. Do not manufacture missing OHLC or change loader minimum.
- Deterministic internal protection hooks, no-op default, fake collaborators in
  tests: both conflict policies are ordered/audited, stop exit cancels targets,
  closing/reversal invalidates old-side protection, intrabar events follow open.
  No native stop submission/pricing or misleading stop payload.
- Preserve grid isolation/failure counts, snapshots/hash, frequency metadata.
  Explicit wrong mode fails with no automatic fallback.
- Document public nonbreaking access to owned per-run portfolios and immutable
  journals. Reuse equity metrics, explicitly reject legacy compare_stakes and
  event avg_trade_return misuse according to plan.
- Implement independent plan examples, causality perturbation, immutable past
  state, mixed grids and unchanged legacy tests. Document current capabilities
  and exclusions in README/architecture/limitations/test goals/roadmap.

## Constraints

Follow [AGENTS.md](../../AGENTS.md), [WORKFLOW.md](../WORKFLOW.md), canonical plan.
Base is Task2's exact verified published commit; no merge wait or branch switch.
Ralph owns gates/review/publication. Reuse iter_bars, snapshot/normalization,
ledger and metric_math. Don't duplicate accounting or rewrite legacy economics.
No native stops/take profit/trailing, worked strategy, slippage/liquidity/partial
fills, robustness CLI, multicurrency/multiasset/live features, packaging,
dependencies/tooling changes or weakening assertions.

## Context

Read predecessor APIs/tests, data_models.py, base_strategy.py, backtester.py,
performance.py, metric_math.py, snapshot/frequency regressions,
[test goals](../../tests/README.md) and [bug workflow](../bugs/README.md).
Actual explicit dispatch supersedes issue6 Task7 auto-detection; broad robustness
and native stop capabilities remain later work.

## Verification

Meaningful behavioral TDD with independent arithmetic. Complete suite/Ruff/Black,
both Pylint scopes >9.5 and zero E/F, plus fresh review before commit/push.
Persist qualifying bug reports/index even if fixed. Report exact base/commit,
actual validation and limitations; don't claim issue6 fully resolved or remote
CI/live data exercised without evidence.
