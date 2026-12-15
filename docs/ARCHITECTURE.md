# Architecture and current contracts

This document describes the checked-in implementation. Planned event-driven
execution, risk controls, visualization, and walk-forward optimization are in
the [roadmap](ROADMAP.md). Numerical and API limitations are tracked in
[known issues](KNOWN_ISSUES.md).

Development automation lives separately in `scripts/`: the local
[Ralph controller](RALPH.md) manages approved task worktrees and quality evidence.
It is not imported by the backtesting runtime and does not alter the data or
accounting flow below.

## Modules and data flow

| Module | Responsibility |
| --- | --- |
| `main.py` | Example AAPL parameter grids, console summaries, CSV export, and SMA/EMA comparison. |
| `backtester.py` | Sequential parameter evaluation and ranking by Sharpe ratio. |
| `base_strategy.py` | Configuration, data loading and validation, lazy bar iteration, vectorized execution, basic metrics, and CSV export. |
| `data_models.py` | Frozen Instrument, DataMetadata, and OHLCVBar dataclasses. |
| `event_strategy.py` | Independent event callback contract, immutable state/context/targets/decisions/configuration, and execution/policy enums. |
| `trading_ledger.py` | Engine-owned fractional net-position accounting and immutable ordered audit records; no event loop. |
| `strategies/ma_strategy.py` | SMA-based target exposure. |
| `strategies/ema_strategy.py` | EMA-based target exposure. |
| `performance.py` | Portfolio analysis, optional metrics, and pure stake comparisons. |
| `metric_math.py` | Shared required-metric calculations and portfolio validation. |
| `exposure.py` | Shared proportional and fixed cash portfolio construction. |

```mermaid
flowchart LR
    M[main.py: parameter grid] --> B[Backtester.run_backtest]
    B --> S[New strategy per parameter set]
    B --> D[Lazy supplied-data or Yahoo snapshot cache]
    D --> CACHED[Independent copy of cached prices]
    S --> CACHED
    CACHED --> G[generate_signals]
    G --> E[execute_trades: portfolio DataFrame]
    E --> A[PerformanceAnalyzer.analyze]
    A --> R[Metrics plus parameters, sorted by Sharpe]
    R --> O[Console and CSV]
    C[Custom DataFrame] --> B
    C --> L[Direct strategy.load_data]
    L --> G
```

The public grid runner accepts ticker/dates or a single-instrument
DataFrame. A supplied frame takes precedence, even if invalid; dates describe
the request without filtering that frame. Construction captures a deep copy
before lazy validation, so later caller edits do not change selected input.
Each grid iteration creates a strategy with a deep copy of configuration and
parameters. The first configuration that reaches loading obtains one normalized
price snapshot; all later configurations and strategy grids on that backtester
receive independent deep copies through `load_data(price_data=..., ticker=...)`.
This protects the shared baseline from strategy mutations. Scalar custom values,
column order (after moving date to the index), and pandas dtypes survive.
Mutable nested object-dtype cells are outside the isolation contract.
The loading domain owns normalization and `_validate_data`. The runner hands
copies and scoped model context to the existing loader signature. Unchanged
validated snapshots reuse normalization; a custom loader's modified input or
custom validator is validated again. Context is cleared after the loader returns,
so a subsequent public load replaces previous instrument/metadata values.

The lazy cache key is `(resolved_label, str(start), str(end))`; the label is
the stripped/uppercased symbol or `provided_data` when identity is unknown.
`refresh_data()` clears cached success, acquisition errors, metadata, and run
history without fetching. Changing the request key invalidates these too.
Acquisition errors are cached until refresh or key change, avoiding repeated
provider requests for every failing configuration. Empty grids do not fetch.
Separate backtester instances have separate caches; this is not a disk cache.
For supplied data, refresh revalidates the retained constructor copy without
network access. Label changes invalidate snapshots/history without changing the
source. Use a new runner to change supplied content or metadata; there is no
replacement-data setter.

## Configuration and input

`TradingConfig` defaults to `initial_capital=100000.0`,
`transaction_cost_bps=0.1`, annual `risk_free_rate=0.02`, `stake=None`,
`exposure_mode="proportional"`, and `periods_per_year=None`. A missing stake means
initial capital. Capital must be finite and positive; stake must be finite and between zero and capital;
costs must be finite and nonnegative; the annual risk-free rate must be finite.
Valid modes are `proportional` and `fixed_cash`.
One basis point is `0.0001` as a return fraction.

`Backtester(ticker=None, start=None, end=None, initial_cash=100000.0,
stake=50000.0, commission=0.001, optional_metrics=None, *,
exposure_mode="proportional", price_data=None, instrument=None, metadata=None,
periods_per_year=None)`
forwards stake, mode, and factor into execution and analysis configuration.
It converts commission to basis points with `commission * 10000`. Its default commission
means 10 basis points, unlike the direct config's 0.1 basis points.

The modes share delayed signals and proportional fees but allocate differently:

| Mode | Exposure and accounting |
| --- | --- |
| `proportional` (default) | Use the constant fraction `stake / initial_capital` of evolving equity. Actual returns and position equal their unit values times that fraction. Equity compounds those returns. |
| `fixed_cash` | Use cash notional `stake * unit_position` each row. Cash PnL is `stake * unit_strategy_returns`; actual return is PnL divided by prior equity, and position is cash notional divided by prior equity. Add PnL to prior equity. |

With zero costs, capital 100, stake 50, and market moves +20% then -10%,
proportional equity is `100 * 1.1 * 0.95 = 104.5`; fixed cash equity is
`100 + 50 * 0.2 - 50 * 0.1 = 105`. Both modes apply costs once in execution.
Unused cash earns no interest. Fixed cash mode rejects a desired absolute
notional greater than prior equity; it neither borrows nor silently caps size.
There is no margin model. Fees cover changes in the unit signal, not additional
trades to rebalance exposure after price drift. This is a return simulation,
not a cash/share/order ledger.

`TradingStrategy.load_data(price_data=None, ticker=None, start=None, end=None,
*, instrument=None, metadata=None)`
uses a provided DataFrame in preference to the ticker arguments:

- Supply `date` and numeric `close` columns. Use datetime values for `date`:
  the direct-data path does not convert strings to datetimes, and validation
  rejects nondatetime or missing timestamps. Dates become the sorted index.
- Canonical optional fields are `open`, `high`, `low`, and `volume`. Missing OHL
  produces one warning naming every absent column per normalization. Missing
  volume alone does not warn. No optional columns are synthesized; their supplied
  cells, including missing values, are preserved without close-style validation
  or filling. Custom columns are not renamed or filled.
- At least 200 rows are required regardless of strategy lookback. Zero or
  negative closes raise `ValueError`.
- More than 5% missing closes raises `ValueError`; smaller amounts are
  forward-filled with a warning. Leading missing values can remain missing.
- Gaps exceeding five days and absolute daily price changes exceeding 50%
  produce warnings rather than rejection.
- Otherwise, provide ticker, start, and end. The loader strips and uppercases
  the ticker, calls `yfinance.download(..., auto_adjust=True)`, flattens
  single-ticker MultiIndex columns, and maps only Open/High/Low/Close/Volume
  to lowercase names, retaining the full frame. OHLC prices reflect the
  provider's split/dividend adjustments; volume is retained as returned.
  No separate dividend cash flow is added. Empty downloads and fetch/validation failures raise `ValueError`.
  There is no raw/adjusted runtime selector. Custom DataFrame price basis remains
  the caller's responsibility.

Duplicate dates and strategy parameter ranges are not comprehensively validated.
Execution rejects nonfinite or nonpositive prices, including unresolved leading
missing values, and requires finite, aligned signals within [-1, 1].

### Identity and descriptive metadata

`Instrument(symbol, currency=None, exchange=None, asset_type=None)` and
`DataMetadata(source=None, interval=None, timezone=None, price_basis=None)` are
frozen standard-library dataclasses in `data_models.py`. The symbol must be a
nonempty string; optional descriptive fields accept strings or None. Explicit
instruments retain their values and win identity resolution; ticker comparison
strips whitespace and ignores case, rejecting conflicts. A ticker alone yields
a normalized symbol; neither yields `instrument=None`, not an invented symbol.
Instrument-only Yahoo requests use its symbol and require start/end dates.

Strategies expose copied `instrument` and `metadata` before custom loading and
signal generation. Explicit metadata stays as supplied, including unknown fields.
Without explicit metadata, Yahoo loads record source `yfinance`, interval `1d`,
and price basis `adjusted`; supplied input leaves fields unknown. DataFrame attrs
are not interpreted. Generated provider facts are exported separately and cannot
be overwritten by caller descriptions. Metadata does not change accounting,
prices, timezone, or currency. Interval labels constrain whether the legacy
annualization default is allowed; they never select a factor or calendar.

### Lazy bars

`iter_bars(data)` in `base_strategy.py` consumes the owned, sorted, date-indexed
frame from loading; it does not reparse or renormalize input. It yields one
frozen `OHLCVBar` per requested row, without materializing all bars. Timestamps
retain nanosecond precision and timezone. Required close is finite and positive;
present optional market values must be real numbers. Missing optional columns
or cells yield None. The source frame remains unchanged, and iteration emits
no repeated missing-column warnings.

Non-market columns become copied read-only `extras`, retaining scalar values,
missing values, names (including non-identifiers), and integer/boolean types.
Nested nonscalar payloads are rejected by bars; recursive freezing is not offered.
Already yielded bars are independent of later source edits. Instrument and
dataset metadata stay on the strategy, not each bar.

The iterator is an in-memory data interface, not event dispatch or file streaming.
The timestamp labels an observation, not inferred availability. The event
callback interface and explicit-fill ledger below are available; dispatch,
interval boundaries and engine look-ahead protection remain separate work.
Vectorized execution below is unchanged.

## Strategy extension and execution

Subclass `TradingStrategy`, call `super().__init__(config)`, and implement
`generate_signals()`. For grid evaluation, the constructor must accept
`config=` and the keys supplied by each parameter dictionary. Return a numeric
`pd.Series` indexed exactly like `self.price_data`, using only information
available at each row. A custom `load_data` override used by the grid runner
must accept `price_data=` and `ticker=`. Older ticker-only overrides are
incompatible with the cached-data handoff and must be updated.

Signals are target exposure: `1` is long, `-1` is short, and `0` is flat.
Zero does not preserve a prior position. Fractional signals are also allowed.
The executor multiplies these values by market returns; it has no order book,
cash ledger, share quantities, slippage, or stop-loss processing.

Both example strategies compare their short and long averages at every row.
They output zero on equality. SMA uses full-window rolling means, so its
warm-up rows remain flat; EMA uses `ewm(span=..., adjust=False)` without the
same full-window warm-up. These are sustained exposure signals, not isolated
crossover events.

`execute_trades()` requires loaded data and replaces `self.portfolio` with:

| Column | Calculation |
| --- | --- |
| `signal` | Validated strategy output in [-1, 1], aligned exactly to the price index. |
| `market_returns` | Close-to-close percentage changes, with initial return zero. |
| `unit_position` | Previous row's signal, with initial position zero. |
| `unit_strategy_returns` | Unit position times market return minus proportional unit transaction costs. |
| `position` | Actual exposure fraction: unit position times allocation in proportional mode; cash notional divided by prior equity in fixed cash mode. |
| `strategy_returns` | Actual equity return calculated using the chosen mode. |
| `portfolio_value` | Compounded actual returns, equivalent to cumulative cash PnL plus initial capital in fixed cash mode. |
| `exposure_mode` | The mode string, persisted on every row for later analysis/comparison. |

Exposure from row `t-1` applies to the close-to-close return at row `t`.
This is a one-row delay, not a model of execution at the next opening price.
Unit costs are the absolute change in unit position times
`transaction_cost_bps / 10000`. Starting exposure is zero, so the first long
or short entry incurs its fee. A reversal from 1 to -1 incurs twice the unit
fee. There is no automatic liquidation or additional fee at the final row.

The first portfolio row has zero position and return, and initial capital as
its value. Exact bankruptcy (zero equity) is allowed, while actual returns below
-1 and negative or nonfinite equity are rejected. Unit columns retain the
strategy's unallocated path, including at zero allocation, for stake comparison.
After fixed cash equity reaches zero, only flat rows with zero PnL are accepted.

### Event strategy interfaces

`event_strategy.py` defines the independent abstract `EventDrivenStrategy`.
It accepts an optional frozen `EventConfig` and requires only
`on_bar(bar: OHLCVBar, state: TradingState) -> Optional[StrategyDecision]`.
It does not inherit `TradingStrategy`, expose a full-frame loader, or require
`generate_signals`. Existing SMA/EMA strategies need no callback. `TradingState`
is a concrete frozen dataclass in the same module; `typing.get_type_hints`
resolves it at runtime without a caller-supplied namespace.

`ExposureTarget(fraction)` and `CashTarget(amount)` are frozen values describing
TOTAL signed desired positions, not trade deltas. Both reject booleans, strings,
containers, complex values, NaN, and infinity; accepted real scalars are stored
as finite floats. Exposure fractions must be within [-1, 1]. Cash amounts are
account-currency notionals whose affordability is deferred to execution.
Negative means short and zero requests flat. `StrategyDecision(target)` accepts
only one of these typed targets; its fields and nested target fields are frozen.
Legacy `stake` and `exposure_mode` do not reinterpret or multiply target units.

`EventConfig` contains `initial_capital=100000.0`, `transaction_cost_bps=0.1`,
annual `risk_free_rate=0.02`, and `periods_per_year=None`, reusing common
`TradingConfig` validation (including the shared frequency validator). It adds
strict nonboolean real scalar validation and contains no legacy sizing fields.
Its policy fields require enum instances, not strings:

| Setting | Default | Alternative and planned meaning |
| --- | --- | --- |
| `rebalance_policy` | `RebalancePolicy.EVERY_BAR`: maintain an active target at each eligible opening. | `ON_DECISION`: rebalance only after an explicit decision, including a repeated target. |
| `stop_conflict_policy` | `StopConflictPolicy.STOP_FIRST`: resolve opening protection before target instructions. | `TARGET_FIRST`: apply the opening target before evaluating protection on resulting holdings. |

These policies describe the approved future engine contract, not implemented
simulation. Before the first target the planned account stays flat; callback
`None` retains an instruction rather than cancelling it. Completed-bar decisions
are intended for the next opening. Opening conflict policy never uses future
intrabar prices. No public stop payload or event loop is delivered here;
state and accounting primitives are described below. The
[canonical plan](plans/event-driven-execution.md) owns the remaining execution
semantics; external feature causality remains the
strategy author's responsibility.

`Backtester.run_backtest(..., execution_mode=ExecutionMode.VECTORIZED)` defaults
to unchanged vectorized execution. `execution_mode` must be an enum, with
invalid values raising `TypeError` even for empty grids. Every nonempty
ON_BAR grid entry for an `EventDrivenStrategy` records a `NotImplementedError`
explaining that execution awaits Task 3. A class on the wrong route records a
`TypeError` requiring the appropriate base class. These failures occur before
strategy construction or data acquisition and preserve grid failure counts;
there is no automatic detection or fallback. Empty grids attempt no runs.
The existing snapshot cache and vectorized economics remain unchanged.

### Event state and audit ledger

`TradingState` exposes the observation `timestamp`, optional `Instrument`, cash,
equity, signed fractional quantity, signed marked value and actual exposure,
average entry (None when flat), gross realized/unrealized price P&L, cumulative
fees, both policy enums, and frozen `TradingContext`. The context holds optional
active/pending `TargetInstruction(decision_id, target)` values and a tuple of
opaque protection IDs. Those IDs describe internal context, not stop submission
or trigger support. A caller-owned sequence of IDs is copied to a tuple.
Snapshots contain neither completed-trades lists nor accumulated bar/journal
history; constructing one takes constant space with respect to run length.

`FillLedger(EventConfig(...), instrument=None)` is mutable engine-owned state in
`trading_ledger.py`. Do not pass it to callbacks. Its operations are:

- `fill(quantity, price, *, timestamp, phase=ExecutionPhase.OPENING,
  reason="target rebalance", parent_id=None)` applies an explicit signed quantity
  delta and returns a tuple of new immutable `AuditRecord` values. It does not
  size targets or enforce target funding bounds; the Task3 caller owns those.
  With an active target, the default parent is its originating decision ID.
- `snapshot(timestamp, price)` marks holdings without mutating balances, adding
  fills, or copying the journal. At positive equity actual exposure is signed
  marked value divided by equity; flat zero-equity accounts report zero exposure.
  Nonfinite/negative equity and nonflat zero-equity marks fail explicitly.
- `record(kind, AuditLocation(timestamp, phase, reason, parent_id=None), *,
  decision=None, context=None)` appends a decision, action, cancellation,
  rejection, or final unfilled outcome. Only DECISION accepts/requires a
  `StrategyDecision`. Optional replacement context must reference preceding
  matching journal decisions. Accounting stays unchanged. Scheduling, policy
  ordering, cancellations and rejection recording remain the engine's duty.
- `journal` exports an immutable tuple on demand. It is separate from callback
  state; exports copy record references, never mutable records. Earlier exports
  do not grow when new records are appended.

Each journal record has a deterministic one-based `record_id`, kind,
`AuditLocation`, before/after `AccountBalance`, before/after instruction context,
and immutable `EventConfig` (including fee and policy settings). Fill records
add signed quantity, price, fee, portion label, and shared `fill_id`. Decision
records retain the typed target. Parent IDs must reference existing local records.
The timestamp remains the original bar label, including timezone/nanoseconds;
`ExecutionPhase` distinguishes OPENING, INTRABAR, CLOSE and FINAL without
inventing an exchange-open time. Independent identical ledgers emit equal
records; no process-global IDs or wall-clock timestamps enter this journal.

The accounting follows the [canonical plan](plans/event-driven-execution.md#state-accounting-and-audit).
Fees equal absolute traded quantity times fill price times basis points / 10000
and debit cash separately from gross price P&L and entry basis. Same-side
additions weight entry by absolute quantities; reductions retain entry; closing
clears it. Reversals emit adjacent close/open records sharing the first record's
ID as `fill_id` and the same causal parent. Their allocated fees sum to the
single fill cost, and the close's after-balance is the open's before-balance.
Exact zero deltas generate no fee or fill record; small nonzero deltas are not
silently treated as flat. Invalid fills leave balances and journal unchanged,
including failures on a reversal's resulting account.

For example, initial capital 3000 with zero fees and buys of 10 at 100 and 10 at
120 gives entry 110. Selling 5 at 130 leaves cash 1450, quantity 15, realized P&L
100 and unrealized P&L 300. At 130, holdings are worth 1950 and equity is 3400.
Both cash-plus-holdings and initial-capital-plus-gross-P&L-minus-fees reconcile.
Short proceeds credit cash while negative holdings remain liabilities in equity.

This is one averaged position in a single instrument/account currency, using
fractional units. There is no lot accounting, futures multiplier, FX, borrow,
margin, interest, slippage or automatic liquidation. Ledger primitives are not
integrated into `Backtester` yet: ON_BAR retains Task1's explicit failure until
Task3. Existing vectorized accounting, metrics and frequency contracts remain
unchanged. `exposure.allocate_portfolio` models returns and is intentionally
not used for cash/quantity fills.

## Metric definitions

`PerformanceAnalyzer(initial_cash, stake, commission, optional_metrics=None,
*, risk_free_rate=0.02, exposure_mode="proportional", periods_per_year=None)`
validates configuration and optional metric names.
`analyze(portfolio)` consumes actual `strategy_returns` and `portfolio_value`.
It does not scale returns by stake or charge commission again. It rejects empty
or invalid portfolios. Required columns are `strategy_returns`,
`portfolio_value`, and `position`, all finite. Returns below -1 and equity
inconsistent with compounded returns and initial capital are rejected. Equity
consistency uses relative tolerance 1e-9 and absolute tolerance 1e-8.

`periods_per_year` accepts finite positive real numbers, including fractional
values, but rejects booleans, strings, zero, negatives, NaN, and infinity.
`metric_math.validate_periods_per_year` owns validation, and
`resolve_annualization` owns precedence. With no configured/recorded factor,
only absent interval context or stripped case-insensitive `1d`/`daily` permits
252. Any other declared label requires an explicit factor; no calendar is
inferred.
Execution records the effective factor, original interval label, and boolean
`annualization_legacy_default` in `portfolio.attrs["analysis_settings"]`, without
adding result or portfolio columns. Config retains None when the factor was
omitted.

Standalone analysis prefers an explicit analyzer factor, then the recorded
portfolio factor, then the same daily/absent default. Explicit/recorded conflicts
raise `ValueError`, including in stake comparisons. Resolution does not mutate
analyzer config or source attrs. Comparisons copy context to each rebuilt frame.
The core `calculate_required_metrics(..., *, periods_per_year=252)` takes a
resolved factor; it does not inspect attrs. Strategy metrics resolve their config
against recorded context, preventing silent replay under a changed factor.

Let `r` be actual `strategy_returns`, `V` be `portfolio_value`, and `rf` be the
annual risk-free rate. Let `P` be the effective observations per year. The
initial zero return participates in the mean and standard deviation. Standard deviation is
the sample statistic; fewer than two observations gives zero volatility.

| Metric | Calculation |
| --- | --- |
| `total_return` | Last `V / initial_cash - 1`. |
| `annual_return` | `mean(r) * P`; arithmetic annualization, not CAGR. |
| `volatility` | Sample `std(r) * sqrt(P)`. |
| `sharpe_ratio` | `(annual_return - rf) / volatility`, or zero for zero volatility. |
| `max_drawdown` | Minimum `V / running_peak - 1`, with initial capital included in the peak. |
| `sortino_ratio` (optional) | Excess annual return divided by annualized sample standard deviation of negative `r`; zero with fewer than two negative observations or zero denominator. |
| `win_ratio` (optional) | Positive-return rows divided by all return rows, including the initial zero. |
| `avg_trade_return` (optional) | Mean actual return on modeled exposure-change rows; zero when there are no changes. |
| `calmar_ratio` (optional) | Annual return divided by absolute maximum drawdown; zero when drawdown is zero. |

The optional trade metric measures returns on modeled exposure-change rows, not
completed-trade profit. It uses unit-position transitions when available. For
external fixed cash portfolios it reconstructs cash notional from position times
prior equity, so changes in the equity fraction alone do not count as trades.
Numerically close exposures are treated as unchanged. Short histories and zero allocation yield finite metrics
under the zero-denominator convention. Other sampling frequencies do not
receive automatic annualization adjustment. Regular weekly/intraday inputs can
use an explicit factor (examples in the README). The caller owns sampling
regularity; resampling, calendars, holidays, and missing/irregular-session
correction remain outside scope. The initial zero and annual risk-free-rate
subtraction are unchanged.

`TradingStrategy.calculate_metrics()` and the analyzer share required-metric
calculations through `metric_math.py`. The strategy preserves its existing
`cumulative_return` key as the equivalent of analyzer `total_return`, and stores
its results in `self.metrics`. The grid runner does not populate that dictionary.
Use matching risk-free rates when comparing the two entry points.

`PerformanceAnalyzer.compare_stakes(portfolio, stakes, *, source_stake=None,
exposure_mode=None)` reconstructs each scenario without mutating the analyzer
or input. It infers source mode from the portfolio's `exposure_mode` column,
falling back to analyzer configuration when that column is absent. By default,
comparisons retain source mode; `exposure_mode=` selects another target mode.
Equity and all metrics are recomputed using the selected mode.

Engine portfolios retain finite `unit_strategy_returns` and `unit_position`
together, including at zero allocation. These columns take precedence over an
external source-stake declaration and allow comparison across both modes.

For external portfolios without unit columns, the source stake defaults to
initial capital. Set a positive `source_stake` no greater than initial capital
when their returns already represent partial allocation. Proportional sources
are divided by their source allocation; fixed cash sources recover unit PnL
and exposure from actual returns/positions times prior equity, divided by source
stake. A zero source stake cannot recover a unit path without unit columns.
All external data must still be finite and internally consistent.

Historical pre-fix engine portfolios used full-capital execution regardless of
analyzer stake; do not label them as partial-allocation sources. Old saved
portfolios with missing initial values must be regenerated or explicitly
normalized before analysis. New validation rejects missing/nonfinite or
inconsistent accounting instead of silently skipping values. Corrected entry
costs cannot be recovered merely by replacing missing equity with capital;
re-running execution is preferred.

## Results, errors, and persistence

`Backtester.run_backtest(strategy_class, param_grid, *,
execution_mode=ExecutionMode.VECTORIZED)` returns a DataFrame sorted
by descending Sharpe ratio. It prints and skips exceptions for individual
parameter sets; an empty grid or no successful runs yields an empty DataFrame.
Every result, including an empty one, has DataFrame attributes `attempted`,
`succeeded`, `failed`, and `failures`. Each failure records a copied `params`
dictionary, `error_type`, and `error` text. `last_failures` is reset on each grid
and exposes its failure list. Results include `data_sha256` when a snapshot is
available. Parameter columns derive from the first successful configuration, so
use consistent keys across successful configurations. Rejected configurations
do not determine the output parameter columns. DataFrame attributes are not CSV
columns.

After analysis and before combining parameters with metrics, the runner rejects
any configuration whose parameter names collide with calculated metric keys.
This includes volatility and requested optional metrics. The collision is a
recorded `ValueError`; valid configurations continue and failure counts remain
accurate. An optional metric name remains a usable parameter when that metric
was not requested. Existing noncolliding parameter/metric names are unchanged.

The returned columns are parameters, `total_return`, `annual_return`,
`sharpe_ratio`, `max_drawdown`, and selected optional metrics. Although the
analyzer calculates volatility, the runner omits it from this table. It also
does not return individual portfolios.

- `save_backtest_results(results, strategy_name, output_dir="backtest_results")`
  writes `{ticker}_{strategy_name}_backtest.csv` without an index.
- `TradingStrategy.save_results(output_dir="results")` writes `portfolio.csv`
  with the date index and `metrics.csv` from `self.metrics`. CSV does not retain
  portfolio attrs; preserve analysis settings separately for standalone replay.
  Call `calculate_metrics()` first when using this path.
- Both writers create the target directory, skip empty input, and overwrite
  matching filenames. They do not isolate artifacts by run ID.
- `main.py` runs the example grids, saves summaries, and compares the first
  (highest-Sharpe) row of each result. `--exposure-mode proportional` (default)
  or `--exposure-mode fixed_cash` chooses execution mode and prints its readable
  name. `--help` exits without downloads. Other settings remain hardcoded.
- CLI status 0 requires all requested configurations and exports to succeed;
  partial/all-failed grids and export/report failures return 1, while argument
  errors return 2. Partial successful rows are exported and clearly labeled.

### Price snapshot artifacts

`save_data_snapshot(output_dir="backtest_results")` exports the cached snapshot
without acquiring data. It returns `None` if no current snapshot is available;
otherwise its dictionary contains `data_path`, `metadata_path`, and `sha256`.
The CLI calls it once after both grids, even when some configurations failed.
A snapshot export failure makes the CLI unsuccessful.

Files are `{safe_ticker}_prices.csv` and `{safe_ticker}_data_metadata.json`.
The sanitized ticker permits letters, digits, underscores, dots, and hyphens;
other characters become underscores and surrounding dots are stripped. Existing
files for that ticker are overwritten. CSV contains `date` plus all retained
market/custom columns with UTF-8, LF newlines, and 17-significant-digit float
formatting. Close-only serialization is unchanged; feature additions change
the bytes/hash even when execution returns stay equal. The
SHA-256 covers those exact saved bytes, not an unadjusted provider response.

JSON records ticker, requested and actual dates, row count, UTC retrieval time,
source/provider/version/options, the CSV filename and hash, instrument/metadata
via `dataclasses.asdict`, ordered column/dtype descriptions,
and runs since the current snapshot was acquired. Runs include strategy name,
selected `execution_mode` as a string (`vectorized` or `on_bar`),
parameter grid, execution configuration, analyzer capital/risk-free rate/optional
metrics, effective `periods_per_year`, interval, `annualization_legacy_default`,
and outcome attributes. Factor/origin are null if initial resolution was never
reached or failed; outcome failures explain unsuccessful configurations. These
artifacts preserve the supplied input and recorded settings; they do not guarantee future provider downloads or
cross-version calculations will match. Preserve both files with important
results. Yahoo exports separately record `provider_options.auto_adjust=true`,
`provider_interval=1d`, and `provider_price_basis=adjusted`. Supplied-data exports
record `source=provided_data`, null provider/version/interval/price-basis facts,
and empty provider options, irrespective of caller metadata labels.
Snapshot exports are not an atomic multi-file transaction.

CSV replay uses `pd.read_csv(path, parse_dates=["date"],
float_precision="round_trip")`. Ordinary numeric/string features replay directly;
CSV does not automatically restore all extension/category dtypes. Dtype records
are descriptive provenance, not a generic reader or executable configuration.

These contracts describe the current research implementation. Use the
[roadmap](ROADMAP.md) for proposed extensions and the
[contribution guide](../CONTRIBUTING.md) when changing behavior.
