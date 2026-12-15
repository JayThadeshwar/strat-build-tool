# Mean reversion with native stops: issue #6 Task 6

Status: implemented locally on 2026-12-15; controller quality gates, independent
review and publication remain pending. The [queue](../tasks/native-stops-queue.json)
runs 5A, 5B and then this task on stacked branches without waiting for merges.
The [task file](../tasks/mean-reversion-stop-strategy.md) supplies acceptance
criteria; the [native-stop plan](native-stops.md) owns protection semantics.

## Local implementation evidence

The strategy, 240-row offline module and focused deterministic tests implement
the contract below without changing engine accounting, policies or the loader.
`poetry run pytest -q tests/test_mean_reversion_strategy.py` initially produced
58 behavioral failures against a no-op strategy scaffold (missing validation,
decisions and fills). The expanded scaffold run produced 71 failures and one
pass. The example test first failed because its scaffold returned zero rows.
After implementation, the two new test files passed all 73 cases. The focused
event/stop regression command also passed all 445 cases:

```sh
poetry run pytest -q tests/test_mean_reversion_strategy.py \
  tests/test_mean_reversion_example.py tests/test_event_strategy.py \
  tests/test_event_execution.py tests/test_event_protection.py \
  tests/test_stop_lifecycle.py tests/test_native_stops.py \
  tests/test_native_stop_grids.py
poetry run python -m examples.mean_reversion_with_stop
```

The offline command exited zero and printed all three scenarios, final equity
946.699299 and fees 2.950384. No qualifying defect was found; bug reports/index
are unchanged. This worker has not run the controller-owned full quality gate
or independent review and claims no Pylint scores, commit or publication.

## Strategy behavior

Add MeanReversionWithStopLoss as a separate EventDrivenStrategy in strategies/.
It is long-only and consumes completed OHLCVBar objects and immutable state.
Its constructor accepts EventConfig and parameters compatible with the existing
Backtester parameter-grid convention:

| Parameter | Default | Meaning |
| --- | --- | --- |
| lookback | 20 | Number of completed closes in the simple moving average. |
| entry_threshold | 0.02 | Enter below SMA multiplied by one minus this fraction. |
| stop_distance | 0.05 | EntryRelativeStop distance from the actual entry fill. |
| entry_target | ExposureTarget(0.5) | Positive exposure fraction or positive CashTarget. |

Validate lookback as a nonboolean integer at least two. Fractions must be finite,
nonboolean and strictly between zero and one. Validate the entry target using
the existing typed target contracts, additionally requiring a positive amount.
Do not accept zero/negative entry targets or introduce another sizing API.

Maintain a bounded window of completed closes, including the current close in
the SMA. Before lookback observations, return None. No full future DataFrame,
precomputed future-sensitive indicator, or broad indicator framework is needed.

- When flat, enter only if close < SMA * (1 - entry_threshold). Equality does
  not enter. Return the configured target with EntryRelativeStop(stop_distance).
- When long, exit if close >= SMA by returning a zero target. The exit executes
  at the next open under the existing engine contract.
- Otherwise return None. Do not repeatedly replace protection while holding.
- The engine alone resolves stops, triggers fills, charges fees and accounts
  for positions. The strategy must not duplicate those operations.
- After a stop exit, a fresh qualifying close callback can request entry at the
  following open. No cooldown is added; no automatic same-bar re-entry occurs.

Inherit engine policies, including EVERY_BAR, AFTER_FILL, KEEP_PRICE and
STOP_FIRST defaults. Holding None does not disable configured automatic
rebalancing. Do not silently force ON_DECISION to simplify the example.
The optional CashTarget follows existing funding constraints; there is no
implicit clipping or borrowing. Each run/grid instance owns its indicator state.

## Offline worked example

Provide a runnable module, preferably examples/mean_reversion_with_stop.py:

```sh
poetry run python -m examples.mean_reversion_with_stop
```

Use deterministic synthetic valid OHLC with at least 200 rows, optional volume,
and explicit ExecutionMode.ON_BAR. Respect the current loader minimum instead
of changing framework validation to fit the example. Do not call market-data
providers, use random inputs, or write generated output files by default.

Print configuration, results summary and useful decision/stop/fill audit records
through existing run_portfolios and run_journals accessors. Show both a normal
mean-reversion exit and protection behavior with transparent synthetic inputs.
Keep the network-dependent main.py defaults unchanged. Add README instructions,
parameter semantics and a small execution diagram linking completed-bar decision,
next-open fill, engine protection, and subsequent state. Explain that OHLC does
not reveal the intrabar path; this is an example, not a profitability claim.

## Deterministic evidence

Tests state their goal and use independent prices, quantities and fees. Cover:

- Warm-up boundary and rolling-window eviction, including the current close.
- Entry-threshold equality does not enter; mean equality does request exit.
- Future price changes leave earlier decisions/fills unchanged.
- Close decisions fill at the following open; no final forced liquidation.
- Stop resolves from the actual fill, not the signal close: fill98 and 5%
  distance resolve93.1. A low92 crosses that stop; an opening gap exits at open.
- Mean exits and stop exits charge existing per-fill costs once.
- Holding does not recreate the stop; engine rebalancing remains independent.
- A stop clears stale targets; a later qualifying decision may request re-entry.
- Both positive target types work. Repeated runs and grid configurations have
  independent indicator and protection state.
- Default policies are retained and public overrides reach the engine.
- The example runs successfully without network or generated repository files.

A short unit-level, zero-fee oracle can use nineteen closes100, then close97.
SMA is99.85, so97 is below97.853 and requests entry. At the next open98, 50% of
1000 buys500/98 units with cash500 and stop93.1. With close100 and a valid range
above the stop, SMA remains99.85 and requests exit. The next open101 gives final
equity1000 + 500 * 3 / 98 = 1015.3061224489796. A separate entry-bar range touching
93.1 exits at that price and leaves975 before any later entry. Use low-level
short data for such tests, not a relaxation of the public loader minimum.

## Scope and publication

Reuse existing strategy/configuration conventions, validators, ledger, stop
lifecycle, metadata and audit accessors. Search for existing helpers before
adding any. No short signals, trailing/take-profit orders, optimization,
visualizer, live feeds, robustness runner, dependency or packaging migration.

Use meaningful behavioral TDD, the full shared quality command and a fresh
independent review. Never delete, skip or weaken existing assertions to pass.
Persist qualifying bug findings and index entries, including fixes made here.
Update implemented-capability documentation after verification. Ralph owns
validation and publication within its normal limits; the operator creates a
ready-for-review PR against the verified Task5B branch. Do not merge it.
