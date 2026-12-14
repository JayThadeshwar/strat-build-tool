# Known issues and follow-up work

Reviewed against the repository on 2026-12-15. Remaining findings are from source
inspection unless explicitly stated otherwise. Corrected accounting defects
have deterministic regression coverage described in [test goals](../tests/README.md).
Feature requests live in the [roadmap](ROADMAP.md) and GitHub issues.

Significant verified defects are tracked individually in the
[bug-report index](bugs/README.md), which also defines triage and review rules.
This overview retains unverified concerns and intentional limitations; those
are not automatically confirmed bugs. Detailed report status and evidence live
in the linked files.

## Corrected accounting defects

- **Unsigned signal exit costs:** [BUG-0001](bugs/BUG-0001-unsigned-signal-costs.md)
  records the resolved unsigned-subtraction regression and four tests covering
  both exposure modes at full and half allocation.
- **Consistent allocation:** the default proportional mode sets a constant
  fraction of equity; optional fixed cash mode applies a constant cash stake.
  Execution includes proportional costs and analysis consumes actual returns
  without rescaling them. With zero costs, capital 100, stake 50, and moves +20% then
  -10%, equity now ends at 104.5 (4.5% total return). Previously execution ended
  at 108 (8%) while some metrics used half-scaled returns. Existing result values
  therefore change intentionally. Fixed cash exposure ends at 105 in the same
  zero-cost example.
- **Initial state and fees:** the first row has zero position and return and
  retains initial capital. The first invested row incurs the long or short
  entry fee. Previously the initial row was missing and an immediate entry
  could escape its cost. The initial zero return is included in annualization.
- **One required-metric implementation:** strategy and analyzer calculations
  share metric math, with the strategy's `cumulative_return` key retained for
  compatibility. Drawdown includes initial capital as a possible running peak.
- **Finite edge-case metrics:** small samples and zero denominators return zero
  for the relevant ratios, including Sortino with fewer than two negative
  returns. Invalid nonfinite portfolios and inconsistent equity are rejected.
- **Pure stake comparisons:** comparisons rebuild equity for each allocation
  without mutating the analyzer or input. Engine portfolios preserve unit
  returns and positions even at zero allocation. External partial-allocation
  portfolios must identify their source stake explicitly; the default external
  baseline is initial capital. Source mode comes from portfolio metadata or
  analyzer configuration, and comparisons can explicitly select a target mode.

Regression coverage also validates finite configuration, exposure bounds,
signal alignment, nonpositive/nonfinite prices, and bankruptcy boundaries.
These corrections do not add margin, order execution, or a trade ledger.
Fixed cash mode rejects exposure exceeding prior equity rather than silently
borrowing or resizing. Neither mode charges drift-rebalancing fees; costs track
unit-signal changes.

## Remaining metric limitations

| Finding and evidence | Consequence and follow-up |
| --- | --- |
| Annualization is fixed at 252 observations; annual return is arithmetic mean times 252. | Intraday and other frequencies do not have correct annualization automatically. Define frequency and return conventions before extending data support. |
| `avg_trade_return` averages returns on modeled exposure-change rows; `win_ratio` counts positive-return rows. | These are not completed-trade profitability statistics. Preserve accurate descriptions until a trade ledger is implemented. |
| The first row's zero return participates in statistics. | Results depend on that explicit observation convention; preserve it or document future compatibility changes. |

## Data, strategy, and execution contracts

- `load_data(price_data=...)` requires `date` and `close`, but does not convert
  provided dates to datetime or explicitly validate duplicate dates or numeric
  types. Date-gap checks assume a datetime-like index. Execution separately
  rejects nonfinite and nonpositive prices.
- Up to 5% missing closes are forward-filled; leading missing values can remain.
  Execution now rejects unresolved missing prices; define whether loading should
  reject or explicitly trim unusable leading observations earlier.
- The minimum length is fixed at 200 rows, independent of strategy windows.
  It rejects shorter usable datasets and can accept datasets too short for a
  configured long moving average. Make warm-up requirements explicit.
- Strategy constructors do not validate short/long ordering or all parameter
  ranges. The example filters its grid, but custom callers must handle this.
- The vectorized engine models exposure and returns, without an order book,
  cash/quantity ledger, slippage, borrow costs, or stop-loss execution. These
  capabilities are future work, not guarantees of the current simulation.

## Corrected run reporting and reproducibility issues

- **Parameter/metric collisions:**
  [BUG-0002](bugs/BUG-0002-parameter-metric-collision.md) records the fix and
  regression evidence for custom parameters overwriting measured performance.
  Colliding configurations now fail explicitly; valid runs retain their metrics
  and parameter columns, including when the first configuration is rejected.
- **Failure status:** the CLI now exits 1 for partial/all-failed grids and
  export/report errors, rather than returning apparent success. It displays
  success/attempt counts and failure details while preserving useful partial
  exports. Invalid arguments exit 2; only a complete successful run exits 0.
  All grid result tables carry structured count/failure attributes, and
  `last_failures` exposes the most recent grid's failures.
- **One shared input snapshot:** a backtester now acquires prices lazily once
  per normalized ticker/start/end request and shares independent copies across
  configurations and strategies. Configuration and parameter dictionaries are
  also copied. Cached acquisition failures retry only after `refresh_data()` or
  key change. Snapshot CSV and metadata JSON record exact input bytes/hash and
  run settings/outcomes for inspection and reuse.
- **Explicit Yahoo price basis:** the provider call now sets `auto_adjust=True`
  and consumes adjusted daily `Close`, instead of relying on a provider default.
  Metadata records that choice. Provider-adjusted prices include split/dividend
  adjustments; the engine adds no separate dividend payment. There is no runtime
  price-basis selector.

These changes require ticker-only custom `load_data` overrides used by the grid
runner to accept `price_data=` and `ticker=`. A failed refresh needs an explicit
retry, and independently created backtester instances do not share caches.
Snapshot hashes identify saved data, not a guarantee of unchanged future data.

## Remaining orchestration and library limitations

- The backtester still has no direct public DataFrame input; BYOD is supported
  through the strategy layer. A reusable input API remains future work.
- Per-configuration exceptions are recorded and printed rather than re-raised.
  Library callers must inspect failure attributes; CSV results do not retain
  DataFrame attributes. Snapshot JSON retains recorded run outcomes.
- Result parameter columns come from the first successful entry. Consistent keys are
  the documented grid convention; broader heterogeneous-grid support needs an
  explicit contract and tests.
- The analyzer returns `volatility`, but `run_backtest()` omits it from its
  returned table. The CLI now displays the actual grid parameter keys and
  preserves fractional/text values, but summary output still has a fixed
  metric selection.
- Importing `base_strategy` calls `logging.basicConfig()`. Library logging
  should leave application-wide configuration to the caller.
- `save_results()` writes the existing `self.metrics` dictionary; callers must
  calculate metrics first. Reusing an output directory overwrites fixed names.
  Snapshot CSV and JSON writes are not an atomic pair; archive complete outputs
  separately when keeping multiple runs.

## Packaging and engineering follow-ups

- `pyproject.toml` declares Python `>=3.9`, but there is no tested compatibility
  matrix. Validate the full supported range against locked dependencies before
  making a support promise; do not silently adopt the starter's Python 3.12 pin.
- NumPy is imported directly but is not a direct project dependency. Declare
  direct runtime dependencies explicitly in a future dependency change.
- The repository uses root-level modules and has no configured distributable
  package matching its project name. Dependency-only setup with
  `poetry install --no-root` is the current documented path. Test wheel/sdist
  contents and imports from outside the checkout before publishing a library.
- Poetry now includes Ruff and pytest in its development group, with deterministic
  regression tests, including fixes for the formerly expected failures.
  [WORKFLOW.md](WORKFLOW.md) additionally requires Black compatibility, strict
  Pylint scores above 9.5 in both runtime/full Python scopes, and a fresh read-only
  Codex review for substantive changes, with a documented small-change exception.
  Black/Pylint are not declared in Poetry yet; the workflow gives
  a pinned isolated bootstrap. Adding them to the manifest/lockfile, CI, a unified
  check command, and strict type checking remain follow-ups.
- Some optional arguments have annotations that omit `None`, and not all public
  interfaces have complete annotations. Address these with the future typing
  baseline rather than incidental API changes.
- The repository ignore file now covers generated results, Python/tool caches,
  `.venv`, and editor settings. Keep new generated artifacts out of commits.
- The original README claimed MIT licensing, but no license file is tracked.
  The owner must confirm and add the intended license before distribution.

## Updating this document

For each fix, add a reproducing test where appropriate, link its issue or PR,
and revise the corresponding finding. Update significant defects in their
individual reports and index, retaining resolved history. Keep unverified concerns
labeled as such. Consult [architecture](ARCHITECTURE.md) for current behavior
and [contributing](../CONTRIBUTING.md) for the agreed development standards.
