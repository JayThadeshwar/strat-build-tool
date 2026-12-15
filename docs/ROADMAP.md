# Project vision and roadmap

The intended product is a reusable Python library where developers bring their
own market data and strategies. The library supplies simulation, performance
analysis, and eventually richer execution and risk controls. A production
trading platform is a longer-term possibility, not a current capability.

This direction comes from [issue #7: Goal and Vision of the Package](https://github.com/JayThadeshwar/strat-build-tool/issues/7)
and the repository owner's documentation decisions. The current implementation
supports vectorized SMA/EMA and opt-in next-open event backtests; see
[architecture](ARCHITECTURE.md) for its actual interfaces.

## Issue snapshot

Reviewed 2026-12-15 through GitHub's public API, including open and closed items.
All five issues below were open and had no comments. Items #1 and #2 were merged
pull requests, not issues. GitHub remains the source of truth for current status;
this table records context rather than promising delivery dates or priority.

| Issue | Intended capability | Current boundary |
| --- | --- | --- |
| [#3: Visualizer](https://github.com/JayThadeshwar/strat-build-tool/issues/3) | Plotly equity curves, benchmark comparisons, signal markers, drawdown/returns views, and exports. | Plotly is declared and per-run portfolio copies are available, but no visualizer exists. Static export requirements still need validation. |
| [#4: Parallel processing](https://github.com/JayThadeshwar/strat-build-tool/issues/4) | Configurable workers/backends, progress feedback, reproducibility, and sequential parity. | Parameter grids currently run sequentially and reuse one price snapshot per backtester request. |
| [#5: Walk-forward optimization](https://github.com/JayThadeshwar/strat-build-tool/issues/5) | Train/test windows, out-of-sample evaluation, period metrics, parameter stability, and plots. | Optimization currently ranks configurations on the same full dataset used for evaluation. |
| [#6: Event-driven execution](https://github.com/JayThadeshwar/strat-build-tool/issues/6) | Opt-in `on_bar`, runtime trading state, transaction handling, stop-losses, and a worked strategy example. | Tasks 1–4 are complete, including basic per-fill fees, cash/position updates and audit records. Explicit enum routing implements the revised Task 7 goal. See the [completion record](plans/event-driven-execution.md#completion-record). Task5A adds typed stop commands, policies and lifecycle; Task5B integrates native fixed stop execution locally. Task6 adds the worked long-only mean-reversion strategy and offline native-stop example locally. Controller verification/publication remains required; robustness tools remain future work. Issue #6 is not fully resolved. |
| [#7: Goals and vision](https://github.com/JayThadeshwar/strat-build-tool/issues/7) | Pluggable data and strategies, simulation, metrics, position sizing, risk controls, and market/limit/stop orders. | Single-instrument OHLCV/custom DataFrames and descriptive models work at strategy and grid boundaries; regular non-daily metrics accept explicit annualization factors; richer orders and risk controls remain proposed. |

## Design constraints for future work

- **Preserve existing callers.** The issue examples describe proposals, not
  available APIs. In particular, `Backtester.run()` referenced in #6 does not
  exist; the current method is `run_backtest()`. Adding a required abstract
  `on_bar()` would conflict with the stated legacy compatibility goal unless
  existing strategy instantiation remains supported.
- **Keep data and state explicit.** Define the shared data boundary and isolate
  per-run configuration/state before implementing parallel jobs. Validate worker
  defaults on single-core systems and test sequential/parallel result parity.
- **Test chronology, not performance expectations.** Walk-forward tests should
  prove training/test separation, warm-up handling, and correct aggregation.
  Out-of-sample results are not required to be worse than in-sample results.
  The proposed `Backtester(data, walk_forward=...)` interface is not implemented.
- **Follow the approved execution contract.** The
  [event plan](plans/event-driven-execution.md) defines the merged execution
  contract, records Task 4 completion and bounds later native stop work.
  OHLC observations alone cannot establish an
  intrabar path. Native fixed stops use OHLC touch/gap rules without inventing
  a finer path. The [native-stop plan](plans/native-stops.md) records agreed
  lifecycle and execution decisions for Task5A/5B. The
  [worked-strategy plan](plans/mean-reversion-stop-strategy.md) follows them.
  Their [sequential Ralph queue](tasks/native-stops-queue.json) is explicitly
  approved. Task5A types/lifecycle now support Task5B native execution locally;
  Task6 now adds the worked strategy and offline example locally. Controller
  verification/publication remains required; robustness assessment is pending.
- **Retain underlying results for visualization.** Chart integration needs
  the available per-run portfolios without breaking the summary-table return.
  Verify export dependencies rather than assuming Plotly alone supplies all
  image formats.

## Engineering foundation

Offline regression tests now cover signal timing, transaction costs, accounting,
data validation, and metrics. Allocation is applied consistently during execution,
initial state and entry costs are explicit, required metrics share one
implementation, and stake comparisons preserve caller state. These corrections
are the current vectorized baseline for future execution work. Packaging and
other limitations remain in [known issues](KNOWN_ISSUES.md).

Poetry is retained. Ruff and pytest are configured, with an initial offline
regression suite covering execution, metrics, data loading, and orchestration.
[Test goals](../tests/README.md) describe passing contracts and regression
coverage for corrected defects. The shared quality script and local
[task controller](RALPH.md) automate the current workflow. The
[quality pilot](tasks/quality-gate-pilot.md) adds Poetry pins for Black and
Pylint and a [CI workflow](../.github/workflows/quality.yml) invoking the same
contributor command, `poetry run python -m scripts.quality`.
[Post-merge CI for main at c4e25d2](https://github.com/JayThadeshwar/strat-build-tool/actions/runs/49560409393)
passed; the same revision also passed the local gate with 715 tests. Distribution
and strict type checks remain separate follow-ups.

Production work would require its own design and validation effort around
execution, persistence, failure recovery, monitoring, and operational controls.
This document does not turn that aspiration into an implemented guarantee.

## Maintaining the roadmap

Update this snapshot when an issue materially changes or a feature lands. Link
implemented behavior from the README and architecture documentation, record
compatibility changes, and retain unresolved design questions with their issue.
Avoid copying complete issue specifications into repository documentation.
