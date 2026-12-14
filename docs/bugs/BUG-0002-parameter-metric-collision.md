# BUG-0002: Strategy parameters overwrite calculated performance metrics

| Field | Value |
| --- | --- |
| ID | BUG-0002 |
| Status | resolved |
| Severity | high |
| Discovered | 2026-12-15 |
| Updated | 2026-12-15 |
| Component | `Backtester.run_backtest()` |
| Tested revision | Failure on `f2db6d4d317e7d5b35245f31f05eea61227a7bff`; fix verified as committed in `b16d3ab411c7411040b5f1e96664c4bbfc322714` |
| Affected revisions | Reproduced on `f2db6d4d317e7d5b35245f31f05eea61227a7bff`; introduction not investigated |
| Discovery source | Existing known-issues concern verified with an offline reproduction |
| Related work | No dedicated GitHub issue or fix PR |

## Summary and impact

A valid custom strategy constructor can accept a parameter named `total_return`.
Before the fix, the grid runner replaced the calculated metric with that parameter
value and returned duplicate metric columns while reporting a successful run. This could
silently corrupt results consumed by library callers and exports. Severity is
high because the returned performance measurement is materially false.

The initial reproduction used `total_return`. Regression tests now cover all
five required metrics and all four optional metrics when requested, including
collisions with the ranking metric and volatility (omitted from the result table).
Built-in SMA/EMA parameter names do not collide. Renaming custom parameters to
avoid metric names is a workaround.

## Expected behavior and contract

The [results contract](../ARCHITECTURE.md#results-errors-and-persistence) returns
parameters alongside measured performance. [Contribution rules](../../CONTRIBUTING.md#compatibility-and-correctness)
require preserving numerical meaning and result columns. A flat strategy on flat
prices has total return zero. A caller-supplied parameter must not replace that
measurement. Either preserve both values unambiguously or explicitly reject
the collision. The implemented policy explicitly rejects the configuration,
preserving the result schema for valid callers.

## Reproduction

Verified on macOS arm64, Python 3.11.4, pandas 2.3.3, NumPy 2.3.4,
yfinance 0.2.66. Uses a mocked provider and no network or file exports.
Run from the repository root:

```sh
poetry run python - <<'PY'
from unittest.mock import patch
import pandas as pd
from backtester import Backtester
from base_strategy import TradingStrategy

class FlatStrategy(TradingStrategy):
    def __init__(self, config, total_return):
        super().__init__(config)
        self.requested_return = total_return

    def generate_signals(self):
        return pd.Series(0.0, index=self.price_data.index)

prices = pd.DataFrame(
    {"Close": [100.0] * 200},
    index=pd.bdate_range("2024-01-01", periods=200),
)
with patch("yfinance.download", return_value=prices):
    runner = Backtester(
        "EXAMPLE", "2024-01-01", "2025-01-01",
        initial_cash=1000, stake=500,
    )
    result = runner.run_backtest(FlatStrategy, [{"total_return": 999.0}])
print("empty:", result.empty)
print("succeeded:", result.attrs["succeeded"])
print("failed:", result.attrs["failed"])
print("failures:", result.attrs["failures"])
PY
```

## Actual versus expected results

Before the fix, inspecting columns, return values, and success count showed:

```text
['total_return', 'total_return', 'annual_return', 'sharpe_ratio', 'max_drawdown']
[[999.0, 999.0]]
1
```

Expected: a unique, unambiguous measured total return of `0.0`, or an explicit
collision rejection recorded as failure. `999.0` is the supplied parameter,
not a calculated return fraction. It must not be reported as a successful
performance measurement.

After the fix, the command prints `empty: True`, `succeeded: 0`, `failed: 1`,
and a recorded `ValueError` with the message
`Strategy parameters collide with calculated metrics: total_return`.

## Evidence and cause

In the affected version of [backtester.py](../../backtester.py),
`metrics.update(params)` overwrote calculated metric keys. Building the output
column list from parameter keys plus metric names then selected the overwritten
column twice. Both steps were
inspected and the resulting values reproduced on the recorded revision.

## Suggested resolution

Implemented: after analysis, detect intersections between parameter names and
actual calculated metric keys before merging dictionaries. Record a `ValueError`
for each colliding configuration and keep processing valid configurations.
Build parameter columns from the first successful run so a rejected first entry
cannot introduce duplicate metric columns or hide valid parameter columns.
Names of optional metrics that were not requested remain usable as parameters.

## Regression criteria

- [x] The flat-price, flat-signal reproduction cannot report `999.0` as measured
  total return: either preserve zero unambiguously or explicitly reject the run.
- [x] Collision handling preserves unique result columns; parameters cannot overwrite metrics.
- [x] Check required and requested optional metric collisions, including the
  ranking metric, without unhandled table-construction failures.
- [x] Ordinary SMA/EMA grids keep their metric values, parameter columns, and
  ranking; collision failures, if chosen, have accurate failure metadata.

## Resolution and verification

- Fix reference: [b16d3ab](https://github.com/JayThadeshwar/strat-build-tool/commit/b16d3ab411c7411040b5f1e96664c4bbfc322714).
- Regression tests: [test_backtester.py](../../tests/test_backtester.py),
  `test_metric_parameter_collision_is_reported_as_failed_configuration`,
  `test_metric_collision_preserves_valid_ranked_results_and_exports`, and
  `test_unselected_optional_metric_name_remains_a_valid_parameter`.
- Checks performed: 27 collision cases failed before the fix; the compatibility
  case passed. All 28 now pass, including failure metadata, ranking, CSV exports,
  and snapshot metadata. `poetry run pytest -q`: 248 passed. Ruff lint/format,
  `poetry check --lock`, and `git diff --check` passed.
- Additional validation: all 32 built-in SMA/EMA grid configurations (eight per
  strategy per exposure mode) on the same 400 synthetic prices matched pre-fix
  values, columns, and ranking. The comparison used an ephemeral local script,
  not a tracked regression test or a live Yahoo download.
- Review: an independent agent found no actionable code issues, reran the 48
  backtester tests and focused Ruff checks, and verified a flat-strategy case
  with simultaneous collisions followed by a valid configuration. Documentation
  reproduction commands, local links, and report/index consistency also passed.
- Remaining limitations: collisions are rejected after analysis, so the strategy
  still executes. Consistent parameter keys across successful runs remain the
  documented convention. General heterogeneous-grid support is not added.
- Availability: Verified in the fix commit on
  `fix/bug-reports-and-metric-collisions`; no merge/release claim.

## History

- 2026-12-15: Promoted an existing source-inspection concern to a confirmed bug
  after reproducing metric replacement and duplicate columns offline.
- 2026-12-15: Implemented collision rejection and first-successful parameter
  columns; verified regressions and default-strategy parity before commit.
- 2026-12-15: Resolved after committing the reviewed fix; recorded its immutable
  reference and verification results.
