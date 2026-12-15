# Task 1: OHLCV and DataFrame input

Status: the user accepted this initial scope, the Instrument/DataMetadata models,
and the addition of an OHLCVBar model with a lazy row iterator.
The user authorized Ralph execution. This is Task 1 in the approved
[task order](../tasks/library-queue.json); completion requires controller evidence.
The linked [task](../tasks/ohlcv-data-input.md) is its handoff. Current behavior
remains documented in [architecture](../ARCHITECTURE.md).

## Goal and boundary

Let a single-instrument, daily backtest consume a caller's DataFrame containing
OHLC prices, optional volume, custom feature columns, and explicit metadata.
Keep legacy `date,close` inputs and ticker calls working. Extend the existing
strategy loader and shared snapshot rather than introducing a data framework.
Expose normalized rows as immutable bars for future event-driven strategies;
the iterator does not replace today's vectorized execution.

No file adapters, new providers, multiasset inputs, calendars, resampling,
frequency-aware metrics, event engine, order/fill changes, packaging migration,
or dependency changes belong here. Frequency-aware metrics are separate
[Task 2](frequency-aware-metrics.md). OHLC availability does not enable intrabar
execution. Signal delay, long/short/flat meaning, both exposure modes, costs,
252-period metrics, portfolio/result columns, and failure reporting stay intact.

## Input and missing-column contract

The public DataFrame format still requires a datetime-valued `date` column;
normalization sorts it into the index. Do not add index-only input or automatic
date parsing in this increment. Canonical market columns are lowercase `open`,
`high`, `low`, `close`, and `volume`. Preserve supplied column order after moving
`date` to the index; do not lowercase or rename arbitrary custom columns.

| Missing market columns | Required outcome |
| --- | --- |
| `close` | Raise `ValueError`, including when all market columns are absent. |
| Any of `open`, `high`, `low`, with `close` present | Log one warning naming every absent OHL column, then continue. |
| `volume` only | Continue without a missing-volume warning. |
| None | No missing-column warning. |

Never synthesize OHL from close or fill in volume. This policy concerns absent
market-price columns only: a missing `date`, invalid timestamps/configuration,
insufficient history, or invalid close values can still fail. Retain the 200-row
minimum, rejection of nonpositive closes, the existing greater-than-5% missing
close rejection and at-most-5% close forward fill, leading-missing execution
rejection, and existing gap/outlier diagnostics. Do not fill custom columns or
extend close validation/filling automatically to optional OHLCV cells. Optional
cells are preserved as supplied in this increment; strategies consuming them
remain responsible for their feature requirements.

Use the existing logger warning convention: one missing-OHL warning per built-in
normalization invocation. Reuse the normalized snapshot to avoid repeated grid
diagnostics where feasible; do not add a warning-state framework, global filters,
validation bypasses, or suppression requirements for custom loaders.

## Accepted models and proposed API additions

Use standard-library frozen dataclasses in a new `data_models.py` domain module:

- `Instrument`: required nonempty `symbol`; optional `currency`, `exchange`, and
  `asset_type` strings defaulting to `None`.
- `DataMetadata`: optional `source`, `interval`, `timezone`, and `price_basis`
  strings defaulting to `None`.
- `OHLCVBar`: required `timestamp` and `close`; optional `open`, `high`, `low`,
  and `volume`, plus a read-only `extras` mapping for scalar custom fields.

These are domain models, without an MVC framework or added dependency. Serialize
Instrument/DataMetadata with `dataclasses.asdict` at the JSON boundary; no new
bar serialization API is required. The API placement and
resolution rules below remain proposed defaults within the accepted scope:

- Preserve all current positional arguments to `TradingStrategy.load_data`;
  append keyword-only `instrument=None` and `metadata=None`. Expose the resolved
  instrument and copied descriptive metadata on the strategy for feature code.
- Preserve the existing `Backtester` positional argument order and defaults;
  allow `ticker`, `start`, and `end` to default to `None` and append keyword-only
  `price_data=None`, `instrument=None`, and `metadata=None`. Existing calls such
  as `Backtester("AAPL", start, end)` retain their behavior. New calls can use
  `Backtester(price_data=frame, instrument=Instrument(symbol="EXAMPLE"))`.

The `metadata` argument accepts `DataMetadata`; omitted fields remain unknown.
Carry explicit model values into each run. Do not infer arbitrary DataFrame attrs,
guess currency/exchange/timezone, adjust prices, convert currencies, or change
annualization based on metadata. Daily inputs remain the supported scope;
an interval label does not establish support for another frequency. Document
model field types; these descriptive fields are not execution configuration.

Resolve identity consistently in the strategy and runner: an explicit Instrument
wins; otherwise a supplied ticker provides the symbol using existing ticker
normalization. If both are supplied, reject conflicting symbols after the
existing strip/uppercase comparison. With neither, keep the instrument unknown
and use `provided_data` only as the display/export label, not an invented symbol.
No metadata field controls accounting or silently replaces provider provenance.

| Sources supplied | Selection and dates |
| --- | --- |
| DataFrame, with or without ticker/dates | Use the whole supplied frame and never download, even when it is invalid. Ticker/instrument label it; start/end are descriptive request fields, not filters. |
| No DataFrame, ticker and start/end | Use the existing Yahoo path. |
| No DataFrame, Instrument and start/end | Use its symbol for the same Yahoo path. |
| Neither usable source | Raise the existing missing-source style error. |

The grid must continue calling overrides with only the existing
`load_data(price_data=..., ticker=...)` keywords. Arrange copied instrument and
metadata attributes before that call, retain them through the built-in loader,
and keep them available to `generate_signals()`. Do not add required constructor
or loader arguments for custom strategies. Direct public loads must replace old
metadata when loading a new source; runner propagation must not accidentally
preserve stale metadata between sources.

## OHLCVBar and lazy iteration

Add a reusable `iter_bars(data) -> Iterator[OHLCVBar]` alongside the existing
loading code. It consumes the normalized, chronologically sorted DataFrame with
its `date` index. Reuse the loading boundary rather than adding another source
parser, sort, or copy of the validation policy. Each yielded bar represents one
row; preserve timestamp precision/timezone and custom field names and scalar
values. Keep instrument and dataset metadata in the run context rather than
copying them into every bar.

- Create bars only as requested, without materializing a second list of all
  rows or bar objects. This is iteration over in-memory data, not file streaming.
- Absent OHL columns produce `None` in the corresponding bar fields; absent
  volume also produces `None`. Loading owns the missing-OHL warning, so the
  iterator must not warn again for every row.
- Represent missing cells in optional OHLCV fields as `None` in the bar while
  preserving the original DataFrame cells. Present OHLCV values must be numeric
  for the typed bar; report malformed values clearly rather than fabricating or
  silently coercing prices. The required close must satisfy the existing finite,
  positive execution-price contract; unresolved missing close is not tradable.
- Put all non-market columns into `extras`, including names that are not valid
  Python identifiers. Preserve custom missing values; do not fill them or expose
  them as dynamic attributes. Avoid row conversion that coerces integer or
  boolean features into floats merely because price columns are floats.
- Freeze the bar fields and copy/wrap its extras in a read-only mapping. A frozen
  dataclass containing an ordinary mutable dictionary is insufficient. Only
  scalar feature payloads are supported; do not promise recursive freezing of
  arbitrary objects. Mutating a source row after a bar is yielded must not
  change that bar or another bar's extras.
- Iterate the owned normalized snapshot without changing it. Existing vectorized
  strategies keep their DataFrame interface and need not consume the iterator.

This prepares the data interface for [issue #6](https://github.com/JayThadeshwar/strat-build-tool/issues/6)
without adding `on_bar`, TradingState, order handling, or automatic execution
routing. The timestamp is the supplied observation label, not an inferred
availability time. Before a future engine dispatches complete bars to `on_bar`,
that separate task must define interval boundaries, when bars become available,
and when decisions can fill. Sequential iteration alone does not prevent
look-ahead bias.

## Copying, normalization, and provenance

Search and extend `TradingStrategy.load_data` / `_validate_data` and
`Backtester._get_price_snapshot`, `_select_data_key`, `refresh_data`, and
`save_data_snapshot`. Keep one normalization/validation implementation in the
existing loading domain; a small pure helper there is appropriate only if needed
to share that behavior without repeating it in the runner. `data_models.py` owns
the three accepted dataclasses; the iterator belongs to the existing loading
domain, not a parallel normalization framework.

Copy a supplied frame and capture the immutable models at runner construction so
caller edits before the first grid cannot change the selected input. Normalize
and validate lazily at first acquisition, retain the full frame, and give each run
data/configuration/metadata copies. Preserve scalar custom column names, values,
missing cells, and pandas dtypes in memory through normalization and snapshots.
Do not claim recursive isolation of lists/dicts/other mutable objects inside
object-dtype cells; such feature payloads are outside this increment's contract.

Keep one snapshot across parameter sets and strategy grids, cached acquisition
failures, no acquisition for empty grids, and export without fetching. For Yahoo,
request-key changes and explicit refresh retain their existing invalidation and
retry semantics. For DataFrame input, `refresh_data()` clears normalized cache,
errors, metadata derived from acquisition, and run history; the next grid
revalidates the retained constructor copy without network access. It does not
reread the caller's subsequently mutated frame. Use a new runner for different
DataFrame content/metadata; no new replacement/setter API is required. Request
label changes must never switch a supplied-data runner to Yahoo or attach stale
identity/provenance to an export.

The existing Yahoo adapter should retain every available OHLCV column, mapping
only those provider names to canonical names. Keep its existing single-ticker
MultiIndex handling and explicit `auto_adjust=True`. Preserve adjusted OHLC and
the provider's volume as returned; never describe volume as price-adjusted.
Record the known Yahoo daily interval and adjusted-price policy without guessing
other instrument fields. Fake provider responses must cover this without live
network calls.

Snapshot CSV must include `date` and all retained market/custom columns. Keep
UTF-8, LF, 17-significant-digit float formatting, and SHA-256 of the exact saved
bytes. Extra columns intentionally change CSV bytes and the hash, even if close
returns are identical; close-only input should retain its existing serialization.
Add `asdict` instrument/metadata values and column/dtype descriptions to JSON;
retain request/observed dates, acquisition time, source/provider/options/version,
execution/analysis settings, parameter grids, and truthful outcomes. DataFrame
provenance must say supplied data, never imply a Yahoo download. Caller metadata
must not overwrite generated hash, settings, or provider facts.

CSV preserves column data but does not restore every pandas dtype automatically.
Record dtype descriptions for provenance; restoring categories/nullable types is
the caller's responsibility, not a new generic CSV reader. Keep old close-only
CSV replay using `pd.read_csv(..., parse_dates=["date"],
float_precision="round_trip")` usable, with the new missing-OHL warning. Test
full-column export/replay for ordinary numeric/string features and verify exact
saved bytes independently. Metadata JSON remains descriptive, not executable.

## TDD sequence and acceptance matrix

Implement these as a bounded sequence in one feature task. For each behavior,
add a deterministic failing test, record the intended failure, then implement
the smallest change and run related regressions. Reuse fixtures, not production
calculations for expected answers; retain existing assertions and boundaries.

| Step | Independent acceptance evidence |
| --- | --- |
| 1. Loader and models | Legacy 200-row close-only input succeeds with one warning naming open/high/low; 199 rows still fail. Parameterize each missing OHL column, partial sets, and all OHL absent. Full OHLC with/without volume emits no missing-column warning. Missing close fails. No OHL/volume is synthesized; optional/custom NaNs survive. Existing missing-date, close-value and 5%/above-5% boundaries remain. Both frozen models reject field mutation; unknown fields stay unknown and asdict produces JSON-compatible values. |
| 2. Public DataFrame grids | Direct and grid loads retain feature names/values/dtypes; a custom strategy uses a supplied feature to generate literal expected signals. Patch downloads to fail if called; DataFrame precedence, invalid DataFrames, optional ticker/dates, conflict errors, and unchanged positional Yahoo calls are covered. A legacy override accepting only price_data/ticker still works and can inspect metadata. |
| 3. Isolation and cache | Mutate caller data before acquisition and strategy copies during one run; later runs and the original source remain independent. Replacing a run's immutable model reference must not change other runs. Share one acquisition across two grids; assert warning ownership at normalization without new suppression machinery. Refresh, cached errors, changed Yahoo keys, empty grids, source labels, and no-fetch export retain their contracts. |
| 4. Provider and snapshots | Fake flat/MultiIndex Yahoo OHLCV retains values and auto_adjust=True. Export contains all custom columns; hash equals hashlib.sha256 of actual bytes; changing only a feature changes the hash. JSON truthfully identifies instrument, source, price basis, dtypes, and settings. Old close-only and ordinary full-column CSV replay succeed. |
| 5. Numerical parity | Compare legacy close-only and richer inputs with identical closes using SMA/EMA and both exposure modes; retain existing result columns and fees. Independently pin a 200-row series starting 100, 120, 108 then flat, signals [1, 1, 0, ...], initial cash 100 and stake 50 with zero costs: proportional equity ends 104.50 and fixed cash 105.00, total returns 0.045 and 0.05. Adding metadata/OHLC/features must not change those literals or delayed exposure. |
| 6. Bar iteration | Assert one typed bar per normalized row, chronological order and preserved timestamp precision/timezone. Verify close-only/partial/full OHLCV, None for absent or missing optional market values, and clear rejection of unusable close or malformed supplied market values. Pin literal custom values, including integers, booleans, missing values, and non-identifier column names. Field/extras mutation fails; yielded bars are isolated from source edits and each other. Partial consumption constructs only consumed bars, leaves the frame unchanged, and emits no per-row missing-column warnings. Existing vectorized strategies and results remain unchanged; no on_bar dispatch occurs. |

Primary tests: [loading](../../tests/test_data_loading.py),
[snapshots](../../tests/test_data_snapshot.py),
[grids](../../tests/test_backtester.py), and
[strategies](../../tests/test_strategies.py). Extend nearby execution/metric
tests only when needed to pin compatibility. Do not delete, skip, weaken, or
derive expected outcomes from the implementation under test.

After implementation, update README examples, architecture/data/snapshot
contracts, relevant known-issues entries, and test goals to describe only landed
behavior. Run focused tests, then the complete
[workflow checks](../WORKFLOW.md#validation) and fresh ephemeral read-only Codex
review. No live download is required. This planning change alone does not claim
any new behavior, TDD result, or implemented roadmap capability.

## Implementation evidence (2026-12-15)

Implementation is present in the task worktree; controller validation and review
remain pending. The existing isolated branch was retained. No branch operations,
commit, push, controller changes, or second reviewer were performed by the worker.
The approved plan was reused without expanding into Task 2 or event execution.

The loader now owns shared normalization, identity resolution, and scoped
snapshot handoff. An unchanged validated frame reuses normalization; custom
loader edits and overridden validators still run validation. Frozen models live
in `data_models.py`; lazy `iter_bars` stays in `base_strategy.py`. Snapshot export
retains every column and separates generated provider facts from caller labels.
Execution, exposure, and metric implementations are unchanged.

### Observed red/green checks

- `poetry run pytest tests/test_data_loading.py -q`: initially 15 failed and
  17 passed (missing-OHL diagnostics and absent models); then 32 passed.
- `poetry run pytest tests/test_dataframe_input.py -q --tb=short`: initially
  18 failed for unsupported input/model keywords. The combined loader, grid,
  snapshot, and strategy command below then reached 117 passed / 1 failed
  for repeated diagnostics through a legacy override; validated snapshot reuse
  resolved that failure and all 118 passed. No assertions were weakened.
- `poetry run pytest tests/test_bars.py -q --tb=short`: 18 failures for the
  absent iterator/model API; after implementation all 18 passed. Later scalar
  missing-value/name coverage also passed.
- Explicit null request-date assertions in
  `poetry run pytest tests/test_dataframe_input.py -q --tb=short` produced
  2 failures / 25 passes (`"None"` versus JSON null); recording absent dates as
  null yielded 27 passes.

The integration command used for the 118-pass step was:

```sh
poetry run pytest tests/test_dataframe_input.py tests/test_data_loading.py tests/test_data_snapshot.py tests/test_backtester.py tests/test_strategies.py -q
```

Final runtime regression command, after all implementation changes:

```sh
poetry run pytest tests/test_data_loading.py tests/test_dataframe_input.py tests/test_bars.py tests/test_data_snapshot.py tests/test_backtester.py tests/test_strategies.py tests/test_execution.py tests/test_exposure.py tests/test_performance.py tests/test_cli.py -q
```

Result: **311 passed**, no skips or expected failures. Literal evidence includes
104.50/105.00 final equity and 0.045/0.05 returns, unchanged delayed positions,
exact UTF-8/LF CSV bytes with 17-digit floats, and SHA-256 computed independently
from those bytes. Existing regression assertions remain intact.

Ruff lint/format and Black compatibility passed on the six changed/new Python
files (`base_strategy.py`, `backtester.py`, `data_models.py`,
`tests/test_data_loading.py`, `tests/test_dataframe_input.py`, and
`tests/test_bars.py`). Targeted Pylint on those files scored
9.822904368358914 with zero error/fatal diagnostics (exit 28 for remaining
warning/refactor/convention messages). This is diagnostic evidence, **not** the
required pair of complete repository Pylint scopes. Both README Python examples
ran with downloads blocked; updated-document local link targets exist.

The worker did not run the shared quality gate or independent review because
this approved controller run assigns them to Ralph, along with publication and
completed PR-description preparation. No full-gate, remote CI, review, commit,
or push success is claimed. No qualifying significant defects were identified;
this is the approved input extension, not a claim that previously unsupported
grids or bars were bugs.

The issue #6 recheck was attempted through GitHub (reauthentication required)
and the public-page fallback (unavailable). Its event-engine scope remains
excluded; implementation follows the supplied approved plan. No live provider
call was used. Daily/single-instrument scope, descriptive metadata, scalar-only
bar extras, nonrecursive object-cell isolation, and caller-managed restoration
of CSV extension dtypes remain explicit limitations.
