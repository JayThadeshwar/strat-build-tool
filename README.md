# strat-build-tool

A Python framework for experimenting with trading strategies and historical
price data. The goal is a reusable library where users bring their own data and
strategies, while the framework handles simulation and performance analysis.
The current implementation supports vectorized and opt-in next-open event
backtests from a source checkout. Production trading is a future direction.

## Current capabilities

- Load Yahoo Finance adjusted daily OHLC with provider volume, or supply a
  single-instrument pandas DataFrame to a strategy or parameter grid.
  Retain custom columns and descriptive metadata in the shared price snapshot.
- Iterate normalized data lazily as immutable OHLCV bars.
- Run independent event strategies with `ExecutionMode.ON_BAR`: completed-bar
  decisions fill only at the next open, using signed exposure or cash targets.
- Protect the current net position with native absolute or entry-relative stops,
  with explicit activation, replacement, cancellation and addition-rebase rules.
- Inspect owned per-run portfolios and immutable journals, including fractional
  fills, fees, instruction changes, rejections and final unfilled decisions.
- Run simple moving average (SMA) and exponential moving average (EMA)
  strategies, or implement a custom strategy.
- Run the long-only `MeanReversionWithStopLoss` event strategy and its offline
  worked example using native protection.
- Choose proportional/compounding or fixed cash exposure.
- Evaluate parameter grids sequentially and rank results by Sharpe ratio.
- Calculate total return, annual return, Sharpe ratio, maximum drawdown, and
  volatility through `PerformanceAnalyzer`. Optional metrics are Sortino ratio,
  win ratio, average trade return, and Calmar ratio.
- Select explicit observations per year for regular daily, weekly, or intraday
  metrics; omitted factors retain legacy 252 only for daily/absent context.
- Print comparisons and export CSV files. The grid result table includes four
  required metrics and requested optional metrics; it omits volatility.

Signals represent exposure: `1` is long, `-1` is short, and `0` is flat.
Execution uses the previous row's signal. This is a return-based simulation;
the vectorized route has no order book, cash ledger, or stop-loss engine.
See [architecture](docs/ARCHITECTURE.md) for exact behavior and
[known issues](docs/KNOWN_ISSUES.md) before interpreting results. Significant
defects and their verification history are tracked in the
[bug-report index](docs/bugs/README.md).

## Setup

Install Poetry 2.1.3 and Python 3.11 for development, then run from a checkout:

```sh
git clone https://github.com/JayThadeshwar/strat-build-tool.git
cd strat-build-tool
poetry env use python3.11
poetry install --no-root --with dev
poetry check --lock
```

`--no-root` installs the locked dependencies without trying to install this flat
source tree as a package. Run commands from the repository root so its modules
are importable. Initial dependency installation requires network access.

The project declares Python `>=3.9`; compatibility across that range has not
been validated against the dependency set. The existing development environment
uses Python 3.11.4. The pinned Black/Pylint development tools require Python
3.11 or newer and are omitted by Poetry on older interpreters; running the full
quality gate requires them. This does not change the library's declared minimum
or establish a supported-version matrix. See [known issues](docs/KNOWN_ISSUES.md)
for packaging and Python-support follow-ups.

## Offline example

After setup, this example runs without market downloads or file output. Start
`poetry run python` from the repository root and paste the following code:

```python
import math

import pandas as pd

from base_strategy import TradingConfig
from performance import PerformanceAnalyzer
from strategies.ma_strategy import SimpleMAStrategy

prices = pd.DataFrame(
    {
        "date": pd.bdate_range("2020-01-01", periods=300),
        "close": [100 + 0.1 * i + 5 * math.sin(i / 10) for i in range(300)],
    }
)
config = TradingConfig(
    initial_capital=100_000,
    stake=50_000,
    transaction_cost_bps=10,
    exposure_mode="proportional",
)
strategy = SimpleMAStrategy(short_window=20, long_window=50, config=config)
strategy.load_data(price_data=prices)
strategy.execute_trades()

analyzer = PerformanceAnalyzer(
    initial_cash=100_000,
    stake=50_000,
    commission=0.001,
    exposure_mode="proportional",
    optional_metrics=["sortino_ratio", "win_ratio", "calmar_ratio"],
)
print(pd.Series(analyzer.analyze(strategy.portfolio)).round(4))
```

Provide at least 200 rows with datetime `date` values and positive numeric
`close` prices. The example allocates 50% of equity: `stake / initial_capital`
is fixed for the run and applied once during execution. Unallocated cash earns
no interest. The initial portfolio row has zero exposure and return and retains
the initial capital. Analysis consumes those actual portfolio returns without
applying the stake again.

To use constant cash exposure, set `exposure_mode="fixed_cash"` on the config
and analyzer above. It applies the same cash stake to each delayed signal;
profits and losses change equity without increasing that stake. With zero costs,
capital 100, stake 50, and market moves +20% then -10%, proportional exposure
ends at 104.50 and fixed cash exposure ends at 105.00. Fixed cash mode raises an
error if the desired absolute exposure exceeds the equity available before that
row; it does not silently borrow or reduce the requested exposure.

Both modes apply fees to signal changes and leave unused cash earning no
interest. They do not model the extra rebalancing trades that a real fixed-cash
position might require as prices move. See [architecture](docs/ARCHITECTURE.md)
for formulas and stake-comparison behavior.

The same DataFrame can feed a parameter grid without downloads:

```python
from backtester import Backtester
from base_strategy import iter_bars
from data_models import DataMetadata, Instrument

runner = Backtester(
    price_data=prices,
    instrument=Instrument(symbol="EXAMPLE", currency="USD"),
    metadata=DataMetadata(source="synthetic", interval="1d"),
)
results = runner.run_backtest(
    SimpleMAStrategy, [{"short_window": 20, "long_window": 50}]
)
first_bar = next(iter_bars(strategy.price_data))
print(first_bar.timestamp, first_bar.close, first_bar.extras)
```

Lowercase `open`, `high`, `low`, and `volume` are optional. One warning names
missing OHL columns per normalization; missing volume alone does not warn.
Nothing synthesizes these fields from close. Custom feature names, scalar values,
missing cells, and pandas dtypes survive in memory. Only close gaps are filled.
The close-only example above intentionally emits the missing-OHL warning.

`instrument=` and `metadata=` are also keyword-only arguments to direct
`load_data`. An explicit instrument wins; conflicting ticker/symbol labels
raise an error after stripping whitespace and ignoring case. Without either,
identity remains unknown and exports use the label `provided_data`.
A supplied frame always wins over Yahoo arguments, even if invalid; request
dates do not filter it. The runner copies the frame at construction and validates
it lazily. `refresh_data()` reuses that retained copy; use a new runner for new
content or metadata. Each strategy receives independent data, config, and model
copies, including legacy loader overrides accepting `price_data=` and `ticker=`.

Bars freeze fields and copy scalar extras into a read-only mapping. Optional
missing market cells become `None`; malformed numeric fields or an unusable
close fail when consumed. Bar iteration preserves timestamp precision/timezone
and constructs only consumed rows. It does not dispatch `on_bar`, define bar
availability or fills, or provide file streaming. Mutable nested feature objects
are outside the isolation contract. Metadata is descriptive: labels do not
change prices or currencies, or select an annualization factor. Regular
non-daily inputs require an explicit factor as described below.

## Offline mean reversion with native stops

From the repository root, run:

```sh
poetry run python -m examples.mean_reversion_with_stop
```

The [example](examples/mean_reversion_with_stop.py) uses 240 deterministic daily
OHLC rows, explicit `ExecutionMode.ON_BAR`, initial capital 1000 and 10-bps
per-fill fees. It prints parameters, engine configuration, a metrics summary,
final holdings/fees and selected decision, stop and fill audit records from
`run_portfolios` and `run_journals`. It makes no downloads or file exports.
The synthetic scenarios show a normal mean exit, an intrabar stop and an opening
gap stop. The existing Yahoo example in `main.py` is separate.

Import the strategy with
`from strategies.mean_reversion_strategy import MeanReversionWithStopLoss`.
Its constructor accepts these parameters and optional `config=EventConfig(...)`;
the same parameter names work in a `Backtester.run_backtest` grid:

| Parameter | Default | Meaning |
| --- | --- | --- |
| `lookback` | `20` | Integer of at least two; completed closes in the SMA, including the current close. |
| `entry_threshold` | `0.02` | Enter only when flat and `close < SMA * (1 - entry_threshold)`; equality does not enter. |
| `stop_distance` | `0.05` | Attach `EntryRelativeStop(0.05)`, resolved by the engine from the actual fill. |
| `entry_target` | `ExposureTarget(0.5)` | Positive equity fraction, or positive `CashTarget(amount)` in account currency. |

`entry_threshold` and `stop_distance` must be finite, nonboolean and strictly
between zero and one.
Entry targets reuse the shared typed validation and must be positive; cash
targets still fail if the engine cannot fund them including fees. Event targets
are not rescaled by the legacy `stake` setting.

The strategy waits for `lookback` closes. While long it requests a zero target
when `close >= SMA`; otherwise it returns `None` and keeps existing protection.
Each grid/run creates a fresh strategy and bounded close window. Direct engine
callers should also construct a new strategy for each run.

```mermaid
flowchart LR
    C[Completed close and current state] --> D[Rolling SMA decision]
    D --> O[Next open: engine target fill]
    O --> S[Engine native stop protection]
    S --> C
```

For example, nineteen closes of 100 followed by 97 give SMA 99.85 and request
entry. A next-open fill at 98 resolves a 5% stop at 93.1, independent of the
signal close. A low of 92 triggers at 93.1; an already-active stop facing an
opening gap to 90 exits at 90. A stop clears stale targets. A fresh qualifying
close may request entry at the following open; there is no cooldown or automatic
same-bar reopening. A final close decision remains unfilled without another open.

Default `EVERY_BAR`, `AFTER_FILL`, `KEEP_PRICE` and `STOP_FIRST` policies remain
in effect, including in this example. Holding `None` does not disable automatic
rebalancing or its fees. Public policy overrides still control activation,
rebasing and opening conflicts. OHLC does not reveal the intrabar path; this
worked example establishes neither robustness nor profitability. See
[execution contracts](docs/ARCHITECTURE.md#stop-lifecycle-task-5a) for the engine's
price, fee and audit rules.

## Frequency-aware analysis

Set `periods_per_year=` on `TradingConfig`, or as a keyword-only argument to
`Backtester` and `PerformanceAnalyzer`. It must be a finite positive real number
(not a boolean or string). Omission is distinct from explicit 252: absent
interval metadata, `1d`, and `daily` use the legacy 252 default (labels are
stripped and case-insensitive). Every other declared interval requires an
explicit factor. The interval never selects a market calendar.

For example, weekly input uses
`TradingConfig(periods_per_year=52)` with `DataMetadata(interval="weekly")`, or
`Backtester(price_data=weekly_prices, metadata=DataMetadata(interval="weekly"),
periods_per_year=52)`. The 200-row loader minimum still applies.

| Explicit factor | User assumption |
| --- | --- |
| 252 | 252 daily trading observations per year; also the legacy default. |
| 365 | 365 daily calendar observations per year. |
| 52 | 52 weekly observations per year. |
| 19656 | 252 US sessions × 78 five-minute bars per 390-minute full session; excludes early closes and extended hours. |

Annual return remains arithmetic mean return times the factor, and sample
volatility scales by its square root. Sharpe subtracts the annual risk-free rate;
Sortino and Calmar use the same factor. For returns `[0, .1, -.1, -.2, .3]`,
annual return is 5.04 with 252 and 1.04 with 52. Equity, allocation, fees, total
return, drawdown, win ratio, and average trade return are unchanged.

Engine portfolios carry effective factor, interval, and legacy-default origin in
`portfolio.attrs["analysis_settings"]`. Standalone analysis uses its explicit
factor, otherwise the recorded factor, otherwise the daily/absent default rule.
An explicit factor conflicting with a recorded one raises `ValueError`. The
analyzer resolves each call independently, and stake comparisons preserve this
context without mutating inputs or configuration. Snapshot JSON records the same
settings for reconstruction; ordinary portfolio CSV does not preserve attrs.
For an external portfolio, put interval/factor context in that same attrs mapping
or provide the analyzer's explicit factor. Old portfolios without context keep
the legacy daily assumption.

Users must choose a factor appropriate to their observations. No calendar
inference, resampling, irregular-sampling correction, elapsed-time annualization,
or missing-session correction is performed. Factor selection does not validate
sampling regularity or change execution timing.

## Yahoo Finance parameter-grid example

```sh
poetry run python main.py
poetry run python main.py --exposure-mode fixed_cash
poetry run python main.py --help
```

The default is **Proportional / Compounding Exposure**; the second command
selects **Fixed Cash Exposure**. Help is available offline. Both backtest commands
require internet access and write results to the same filenames, overwriting
previous output. The script downloads AAPL data
for `2020-01-01` through the requested end date `2023-12-31`, tests SMA and EMA
parameter pairs, and prints each ranked table. On successful runs it saves:

- `backtest_results/AAPL_SimpleMAStrategy_backtest.csv`
- `backtest_results/AAPL_EMAStrategy_backtest.csv`
- `backtest_results/AAPL_prices.csv`
- `backtest_results/AAPL_data_metadata.json`

The download explicitly uses `auto_adjust=True`; the resulting OHLC prices
reflect Yahoo Finance split/dividend adjustments. Volume is retained as returned
by the provider and is not described as price-adjusted. This is the fixed Yahoo
data basis, with no runtime raw/adjusted selector. There is no separate dividend cash
payment in the simulation. Custom DataFrame users choose and document their own
price basis.

Both grids reuse one cached snapshot on their shared `Backtester` instance.
The CLI prints successes/attempts, failures, best configurations, comparisons,
and the snapshot's paths and SHA-256. The hash identifies the exact saved CSV
bytes. Metadata records the request, observed dates, provider/version/options,
retrieval time, instrument/dataset descriptions, column names/dtypes,
execution/analysis settings, parameter grids, and outcomes. CSV includes every
retained column; a feature-only edit therefore changes its hash. Ordinary CSV
replay uses `pd.read_csv(path, parse_dates=["date"],
float_precision="round_trip")`; restoring extension/category dtypes is the
caller’s responsibility.
Future downloads can differ; preserve the exported pair when retaining a run.

Exit status is **0** only when every requested configuration and export succeeds,
**1** for partial or complete run failures or export/reporting failure, and **2**
for invalid CLI arguments. Successful subsets are still exported and labeled
partial. A snapshot is saved once after both grids if prices were acquired;
a failed download does not create a snapshot.

For library callers, `results.attrs` carries `attempted`, `succeeded`, `failed`,
and structured `failures`; `backtester.last_failures` describes the latest grid.
The cache is keyed by normalized ticker/start/end and persists between grids.
Call `backtester.refresh_data()` to discard prices or a cached download error;
the next nonempty grid attempts acquisition. Changing the request key also
invalidates the cache. `backtester.save_data_snapshot()` exports cached data
without triggering a download.

Edit `main.py` to change the ticker, dates, short/long windows, initial cash,
stake, commission, or optional metrics. `commission=0.001` means 0.1%, or 10
basis points. Direct `TradingConfig` construction instead accepts basis points;
its default is 0.1 basis points.

## Source layout

```text
strat-build-tool/
├── base_strategy.py       # Data loading, lazy bars, vectorized execution
├── data_models.py         # Frozen Instrument, DataMetadata, OHLCVBar models
├── event_strategy.py      # Event interfaces, immutable state/context and targets
├── event_execution.py     # Next-open targets, scheduling and protection seams
├── trading_ledger.py      # Averaged fills and immutable audit journal
├── backtester.py          # Parameter-grid orchestration and CSV export
├── performance.py         # Analysis and stake comparisons
├── metric_math.py         # Shared required-metric calculations
├── exposure.py            # Proportional and fixed cash portfolio construction
├── strategies/
│   ├── ma_strategy.py     # SMA strategy
│   ├── ema_strategy.py    # EMA strategy
│   └── mean_reversion_strategy.py # Long-only event strategy with native stops
├── examples/mean_reversion_with_stop.py # Offline event example and audit
├── main.py                # Online example and strategy comparison
├── scripts/               # Local task controller and quality gate
├── pyproject.toml         # Project metadata and dependencies
├── poetry.lock            # Locked dependency versions
├── AGENTS.md              # Agent workflow and repository rules
├── CONTRIBUTING.md        # Developer standards and verification
└── docs/                  # Architecture, known issues, bug reports, and roadmap
```

`backtest_results/` is used by the online example. A strategy's `save_results()`
method writes `results/portfolio.csv` and `results/metrics.csv` by default;
call `calculate_metrics()` first to populate its metrics. That method uses
`cumulative_return` instead of the analyzer's `total_return` key.

## Extending the framework

For a new strategy, create a module under `strategies/`, subclass
`TradingStrategy`, and implement `generate_signals() -> pd.Series`. Return
finite exposures between -1 and 1 aligned exactly to `self.price_data.index`,
using only information available at each row. Accept `config` and strategy
parameters in the constructor, and
call `super().__init__(config)`. Follow the existing SMA/EMA implementations.

Import your class from `strategies.<module>` and pass it with a list of parameter
dictionaries to `Backtester.run_backtest()`, or load a DataFrame directly into
an instance as in the offline example. Keep the same parameter keys across a
grid. Implement and test validation for new strategy parameters. Each grid
strategy receives independent copies of configuration and cached prices. If you
override `load_data`, accept `price_data=` and `ticker=`; ticker-only overrides
from the older download-per-strategy flow need updating.

Event interfaces live in `event_strategy.py`. Subclass `EventDrivenStrategy`
and implement `on_bar(bar, state) -> Optional[StrategyDecision]`; it requires
neither `generate_signals` nor a full-frame loader. Return
`StrategyDecision(ExposureTarget(fraction=0.5))` for a total 50% long target,
or `StrategyDecision(CashTarget(amount=-50000))` for a total 50,000-unit
account-currency short target. Zero requests flat; `None` retains the active
instruction. These immutable values validate units, not account funding.
`EventConfig` separates common capital/fee/frequency settings and policy enums
from vectorized `stake`/`exposure_mode` sizing. See the
[interface contract](docs/ARCHITECTURE.md#event-strategy-interfaces) for defaults
and the concrete immutable `TradingState` type.

`trading_ledger.FillLedger` provides explicit-fill accounting for the
event engine: one signed fractional net position with weighted-average entry,
gross price P&L, separately debited fees, and linked reversal portions.
Snapshots carry marked cash/equity and immutable instruction context without
copying journal history. See the [ledger contract](docs/ARCHITECTURE.md#event-state-and-audit-ledger)
for its low-level API and single-currency research assumptions.

`run_backtest(..., execution_mode=ExecutionMode.VECTORIZED)` explicitly selects
the existing route; omitting the keyword has the same behavior. Import
`ExecutionMode` from `event_strategy`; strings are rejected. The runner never
detects or falls back between contracts. A strategy on the wrong route records
`TypeError`. For your event subclass, use:

```python
results = runner.run_backtest(
    YourEventStrategy,
    parameter_grid,
    execution_mode=ExecutionMode.ON_BAR,
    rebalance_policy=RebalancePolicy.ON_DECISION,
)
portfolios = runner.run_portfolios
journals = runner.run_journals
best_attempt = results.attrs["run_indices"][0]  # after checking for success
best_portfolio = portfolios[best_attempt]
best_journal = journals[best_attempt]
```

Import `RebalancePolicy` and `StopConflictPolicy` from `event_strategy`.
`EVERY_BAR` is the default: maintain the active target at each open.
`ON_DECISION` trades only after an explicit decision, including repeated targets;
`None` preserves the instruction. `stop_conflict_policy` defaults to
`STOP_FIRST`; `TARGET_FIRST` evaluates opening protection after target fills.

Return typed stop instructions from `on_bar`, alone or with a target. For
example:

```python
from event_strategy import AbsoluteStop, CancelStop, EntryRelativeStop

entry = StrategyDecision(ExposureTarget(0.5), EntryRelativeStop(0.05))
replacement = StrategyDecision(stop=AbsoluteStop(95))
cancellation = StrategyDecision(stop=CancelStop())
```

An omitted `stop`/`stop=None` retains protection; `CancelStop()` explicitly
cancels it. A stop-only instruction carries no target rebalance. Empty decisions
and zero targets combined with new protection reject. Relative distance is a
fraction (0.05 means 5%), resolved from actual entry, not the signal close.

`StopActivationPolicy.AFTER_FILL` and `StopRebasePolicy.KEEP_PRICE` are defaults;
`NEXT_BAR` and `RECALCULATE_ON_ADDITION` are the alternatives. Import these enums
from `event_strategy` and set `stop_activation_policy=`/`stop_rebase_policy=` on
`EventConfig` or as keyword-only `run_backtest` options. Run/snapshot metadata
records their string values. Absolute stops never rebase. See the
[lifecycle architecture](docs/ARCHITECTURE.md#stop-lifecycle-task-5a) for timing.

Native stops protect the entire current net quantity. A long entry at 105 with
5% relative protection resolves to 99.75: AFTER_FILL can exit at 99.75 on an
entry-bar low of 98; NEXT_BAR first activates at the following open. Existing
replacements/cancellations take effect at the next open under either policy.
An adverse gap exits at the opening price, while an intrabar touch exits at the
stop price. A new AFTER_FILL absolute entry already crossing its stop rejects
before any fill or fee. A previously valid replacement crossed by a gap instead
activates and exits. Stop exits clear active/pending targets, preventing automatic
re-entry; a fresh close decision can request entry at the next open.

Event input needs finite positive open/close and normalized unique increasing
timestamps. Native protected bars also require finite positive high/low enclosing
open and close, validated before any bar fill. Unprotected bars retain the
open/close-only contract; volume is optional. No prices are fabricated. The common
200-row loader minimum remains. Strategies receive only completed immutable
bars and state; they may retain delivered observations for history. The full
snapshot stays engine-owned. External feature causality remains your duty.

Exposure targets use post-fee equity. For capital 1000, price 100 and 10 bps,
`ExposureTarget(1)` buys notional 999.000999 with a 0.999001 fee;
`CashTarget(1000)` fails as unfunded. Cash targets keep exact signed notional.
Legacy stake/exposure_mode do not multiply event targets. Existing holdings earn
opening gaps; new holdings earn subsequent intrabar changes. The first row is
initial cash with zero return/exposure; final holdings stay marked at close.
Last-bar decisions have explicit unfilled journal records.

`run_portfolios` returns copied frames in latest-grid attempt order (`None` for
failures). `run_journals` returns tuples of frozen records in the same order,
including audits from failed event runs and empty tuples for vectorized runs.
`results.attrs["run_indices"]` maps sorted result rows to attempt indices without
changing summary columns or their index. Capture these properties before a new
grid replaces them; retained copies/records do not change. Callback failures
never expose a partial portfolio as success.

Required equity metrics and supported optional ratios reuse the existing metric
path. Event portfolios explicitly reject `compare_stakes` (requires rerunning
the strategy) and `avg_trade_return` (a legacy exposure-change statistic).
See [event execution](docs/ARCHITECTURE.md#event-loop-and-owned-results) for
accounting, numerical boundaries and internal protection chronology.

For a new optional metric, add a method to `PerformanceAnalyzer` accepting the
portfolio and actual allocated returns, register it in
`optional_metric_functions`, and
select its key through `optional_metrics`. Document units, treatment of missing
values, and denominator edge cases, and add deterministic tests.

## Development and project direction

Start with [CONTRIBUTING.md](CONTRIBUTING.md). Agents must read
[AGENTS.md](AGENTS.md) and follow [WORKFLOW.md](docs/WORKFLOW.md), then read the
relevant source and [architecture](docs/ARCHITECTURE.md). Poetry is the dependency
manager. Ruff and pytest provide linting/formatting and deterministic regression
tests. After setup, run the same quality command used by CI:

```sh
poetry run python -m scripts.quality
```

[Test goals](tests/README.md) explain each area of coverage and the regression
tests for corrected accounting defects. The complete pre-push workflow also
requires Black compatibility, Pylint scores strictly above 9.5 for runtime and
all Python including tests, and a fresh ephemeral Codex review for substantive
changes. The workflow defines a review exception for small, low-risk changes.
Poetry installs Black 26.12.0 and Pylint 4.2.0 on the development interpreter.
The command also checks the Poetry lock and Git whitespace. The
[CI workflow](.github/workflows/quality.yml) invokes this unchanged shared gate
on pull requests, pushes to `main`, and manual dispatch using Python 3.11 on
Ubuntu, and retains its JSON evidence even on check failure. Tests use offline
synthetic data; installation still requires package downloads. Remote CI results
have not yet been observed.
The [workflow](docs/WORKFLOW.md#validation) documents JSON-evidence options and
the separate review requirement.

[Ralph](docs/RALPH.md) provides a manually started local queue for approved
Markdown development tasks. It uses isolated task branches/worktrees and fresh
Codex processes, enforces checks and review, then pushes the branch and prepares
a completed PR description. It does not create or merge PRs. The
[quality/CI pilot](docs/tasks/quality-gate-pilot.md) supplies the persistent tool
pins and CI integration described above.

The [roadmap](docs/ROADMAP.md) links all five current GitHub issues covering
visualization, parallel execution, walk-forward optimization, richer event
execution with stop-loss support, and the bring-your-own-data/strategy vision.
These are planned capabilities. Plotly is already a dependency, but no
visualizer is implemented. Code and tooling follow-ups are tracked in
[known issues](docs/KNOWN_ISSUES.md).

## License status

The earlier README stated MIT licensing, but this checkout has no license file.
The maintainer must confirm and add the intended license before the documentation
can present licensing as established.
