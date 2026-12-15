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
| Annualization uses an explicit observations-per-year factor, with legacy 252 for daily/absent context only; annual return remains arithmetic. | Callers own sampling regularity and factor selection. Calendar inference, irregular/missing-session correction, and resampling remain unsupported. |
| `avg_trade_return` averages returns on modeled exposure-change rows; `win_ratio` counts positive-return rows. | These are not completed-trade profitability statistics. Event portfolios reject `avg_trade_return`; realized-trade analytics remain later work. |
| The first row's zero return participates in statistics. | Results depend on that explicit observation convention; preserve it or document future compatibility changes. |

## Data, strategy, and execution contracts

- `load_data(price_data=...)` requires `date` and `close`, but does not convert
  provided dates to datetime or comprehensively validate duplicate dates and
  numeric types. Nondatetime/missing dates are rejected. Execution separately
  rejects nonfinite and nonpositive prices.
- Up to 5% missing closes are forward-filled; leading missing values can remain.
  Execution now rejects unresolved missing prices; define whether loading should
  reject or explicitly trim unusable leading observations earlier.
- The minimum length is fixed at 200 rows, independent of strategy windows.
  It rejects shorter usable datasets and can accept datasets too short for a
  configured long moving average. Make warm-up requirements explicit.
- The vectorized SMA/EMA constructors do not validate short/long ordering or
  all parameter ranges. The example filters its grid, but custom callers must
  handle this.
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
  and retains adjusted daily OHLC plus provider volume, instead of relying on
  a provider default.
  Metadata records that choice. Provider-adjusted prices include split/dividend
  adjustments; the engine adds no separate dividend payment. There is no runtime
  price-basis selector.

These changes require ticker-only custom `load_data` overrides used by the grid
runner to accept `price_data=` and `ticker=`. A failed refresh needs an explicit
retry, and independently created backtester instances do not share caches.
Snapshot hashes identify saved data, not a guarantee of unchanged future data.

## Remaining orchestration and library limitations

- Single-instrument DataFrame input is supported in strategies and grids,
  including regular non-daily inputs with an explicit annualization factor,
  with optional OHLCV, scalar features, and descriptive metadata. Optional market
  cells remain unvalidated in the frame; consuming strategies own their feature
  requirements. Typed bars reject malformed numeric values when consumed.
  Nested mutable features, file adapters, calendars, resampling, multiasset
  execution, and generic dtype-restoring CSV readers remain outside this API.
- ON_BAR now dispatches completed-bar targets to the next open, with fee-aware
  sizing, immutable state/journals and per-run portfolios. Typed stop commands,
  activation/rebase policies and a ledger-backed immutable lifecycle execute
  native fixed stops for the entire net position. Protected bars require complete,
  consistent OHLC; unprotected bars keep their open/close-only contract. Real-stop
  acceptance cases supplement the unchanged fake-hook tests. Take profit, trailing,
  intrabar path inference and sensitivity assessment remain future work. There
  is no margin, borrowing, slippage, liquidity, partial fill, multiasset or FX
  model. End holdings stay marked, not liquidated. External features may still
  contain future information; callbacks are not an execution sandbox.
- The worked `MeanReversionWithStopLoss` strategy validates its parameters and
  uses only its bounded completed-close history. It is long-only with a fixed
  entry-relative stop and no cooldown, trailing stop or take profit. Holding
  `None` preserves native protection but still permits configured automatic
  rebalancing. Its synthetic offline example is not a robustness assessment or
  profitability claim; the shared public 200-row minimum remains unchanged.
- [BUG-0023](bugs/BUG-0023-stop-rejection-origin.md) records a Task5B integration
  defect where rejections pointed to unrelated target/stop decisions. The local
  fix preserves lifecycle rejections and records target and stop-exit funding/
  fill failures with the failed operation's decision; publication and final
  independent verification remain controller-owned.
- [BUG-0022](bugs/BUG-0022-stop-replacement-close-roundoff.md) records a Task5A
  self-review defect: a rounded reconstructed close could reject valid replacement
  equality. The lifecycle fix uses the exact observed close and is resolved in
  verified published Task5A commit `1595c053cb869a28b78a0dc1f2d2b6fbb46387d1`,
  with its replacement-equality regression and 801-test verification.
- Event input adds finite positive open/close and unique increasing normalized
  timestamps. High/low/volume remain optional; the shared 200-row minimum is
  unchanged. No automatic calendar/frequency inference is provided.
- Event `compare_stakes` and `avg_trade_return` reject explicitly: the former
  needs strategy reruns and the latter has legacy position-change semantics.
- [BUG-0019](bugs/BUG-0019-invalid-event-bar-missing-rejection.md) records an
  invalid-bar rejection audit omission resolved in Task3 commit `6c1568d`;
  its report links the immutable fix and passing controller/review evidence.
- [BUG-0020](bugs/BUG-0020-zero-target-residual-holdings.md) and
  [BUG-0021](bugs/BUG-0021-affordable-cash-target-rejected.md) record review-found
  event sizing defects resolved in Task3: zero exposure now clears exact holdings
  and old-side protection after price changes; affordable cash targets tolerate
  floating-point residue without resizing or accepting genuine shortfalls.
  Fully funded zero-equity exits now share bounded cancellation handling in
  target sizing and flat ledger settlement; fees and actual notionals remain
  unchanged (see BUG-0021 for ordinary and tiny-account regressions).
  Both reports link fix commit `6c1568d` and passing controller/review evidence.
  These fixes are merged into main at `c4e25d2` (PR #21), with passing
  [post-merge CI](https://github.com/JayThadeshwar/strat-build-tool/actions/runs/49560409393).
  This establishes merged availability, not a packaged release.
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
- Poetry includes Ruff, pytest, and pinned Black 26.12.0/Pylint 4.2.0 in the
  development group. Black/Pylint require Python 3.11 or newer and use matching
  dependency markers; older interpreters omit them and cannot run the full gate.
  This does not raise the library's declared minimum or validate a support matrix.
  Contributors and [CI](../.github/workflows/quality.yml) use the unchanged
  `poetry run python -m scripts.quality` gate, including both strict Pylint scopes.
  [WORKFLOW.md](WORKFLOW.md) retains the separate read-only Codex review for
  substantive changes and its small-change exception.
  [Post-merge CI for main at c4e25d2](https://github.com/JayThadeshwar/strat-build-tool/actions/runs/49560409393)
  passed. The lockfile was resolved with Poetry 2.1.3, and the
  operator completed `poetry install --no-root --with dev` with network access.
  Local version checks confirm Black 26.12.0 and Pylint 4.2.0 run on Python
  3.11.4; `poetry check --lock` passes. The merged event implementation passed
  the full local gate (715 tests) and independent review before publication.
  Strict type checking is separate future work.
- The [local Ralph controller](RALPH.md) depends on installed/authenticated Codex,
  Git remote access, and the development tools. Offline process tests do not
  establish live model or remote-push success. It prepares a copy-ready PR
  description but does not create or merge PRs. Dependencies wait for verified
  default-branch ancestry; a squash merge requires explicit resolution/evidence.
  Reports BUG-0003 through BUG-0018 are resolved on the committed task branch;
  see the [verification record](plans/ralph-task-runner.md#verification). The
  branch is not merged or released.
  [BUG-0003](bugs/BUG-0003-unreviewed-commit-hook-publication.md) records a
  resolved publication-gate gap reproduced while developing the runner: a Git
  commit hook changed the checked tree and the initial implementation pushed it. The report
  tracks post-commit verification and its regression evidence.
  [BUG-0004](bugs/BUG-0004-distinct-failures-stop-task-queue.md) tracks a premature
  queue stop when different failures in one checker shared a repeat key. The
  diagnostic-identity fix preserves the quality gates; issue matching remains
  best effort, especially for incomplete output and model-assigned review IDs.
  Independent review also identified
  [BUG-0005](bugs/BUG-0005-stale-commit-after-revalidation.md), stale publication
  state after revalidation, and
  [BUG-0006](bugs/BUG-0006-interrupted-style-attempt-eligibility.md), lost style
  repair eligibility after an interrupted model call. Their reports retain
  current fix and verification status.
  [BUG-0007](bugs/BUG-0007-review-prose-schema-assumption.md) records the installed
  CLI's prose-only formal review and the separate structured assessment. An actual
  corrected two-call run retained three findings and correctly rejected approval.
  [BUG-0008](bugs/BUG-0008-cross-task-clarification-context.md) records isolation
  of resume clarifications by task rather than copying whole-queue answers.
  Further review found interrupted-worker cleanup
  ([BUG-0009](bugs/BUG-0009-controller-termination-leaves-worker.md)), post-hook
  branch/ref identity
  ([BUG-0010](bugs/BUG-0010-hook-branch-switch-publishes-wrong-ref.md)), and
  retryable description persistence
  ([BUG-0011](bugs/BUG-0011-description-write-prevents-recovery.md)) gaps. The
  linked reports distinguish observed probes, fix status, and regression results.
  [BUG-0012](bugs/BUG-0012-disclosed-limitations-block-clean-review.md) tracks an
  assessment prompt that incorrectly elevated accepted disclosed limitations
  into blockers despite an explicitly clean formal review. Required acceptance
  criteria and actionable findings remain the approval boundary.
  Latest review follow-ups cover pending-verification retry
  ([BUG-0013](bugs/BUG-0013-verification-retry-consumes-implementation.md)), complete
  finding identities ([BUG-0014](bugs/BUG-0014-incomplete-review-blocker-mapping.md)),
  and immediate stopping on malformed/tooling evidence
  ([BUG-0015](bugs/BUG-0015-quality-infrastructure-authorizes-repair.md)).
  Further confirmed review claims cover repairable source diagnostics being
  mistaken for infrastructure failure
  ([BUG-0016](bugs/BUG-0016-source-failures-stop-as-infrastructure.md)), current-task
  clarifications missing from final review
  ([BUG-0017](bugs/BUG-0017-final-review-omits-task-clarifications.md)), and untracked
  task files omitted from the whitespace gate
  ([BUG-0018](bugs/BUG-0018-untracked-files-skip-whitespace-check.md)).
- Some optional arguments have annotations that omit `None`, and not all public
  interfaces have complete annotations. Address these with the future typing
  baseline rather than incidental API changes.
- The repository ignore file now covers generated results, Python/tool caches,
  `.venv`, local `.ralph` state, and editor settings. Keep new generated artifacts
  out of commits.
- The original README claimed MIT licensing, but no license file is tracked.
  The owner must confirm and add the intended license before distribution.

## Updating this document

For each fix, add a reproducing test where appropriate, link its issue or PR,
and revise the corresponding finding. Update significant defects in their
individual reports and index, retaining resolved history. Keep unverified concerns
labeled as such. Consult [architecture](ARCHITECTURE.md) for current behavior
and [contributing](../CONTRIBUTING.md) for the agreed development standards.
