# Regression test goals

These tests protect observable behavior with deterministic synthetic inputs.
They do not download prices, depend on the current date, or evaluate whether a
strategy is profitable. Test names describe the contract and each test's
docstring states its goal. Arithmetic comments explain expected financial values.

## Run and inspect

```sh
poetry install --no-root --with dev
poetry run pytest -v
poetry run pytest --collect-only -q
poetry run pytest tests/test_execution.py
poetry run ruff check .
poetry run ruff format --check .
```

`-v` displays individual test names, while `--collect-only` lists goals without
running tests. Pytest discovers `tests/` and adds the repository root to the
import path for the current flat module layout.

## Coverage and purpose

| File | Goal | Independent evidence |
| --- | --- | --- |
| `test_exposure.py` | Distinguish constant-fraction compounding from fixed cash PnL. | Literal equity paths verify 104.50 versus 105.00, proportional fees, zero stake, insufficient funding, bankruptcy, and source immutability. |
| `test_execution.py` | Preserve delayed exposure, entry/reversal/exit costs, and compounding; require loaded prices. | Prescribed signals isolate execution from indicators. A 10% rise/fall and 10-basis-point fee produce literal expected returns and a hand-computed ending value. |
| `test_strategies.py` | Protect SMA warm-up, EMA initialization, long/short/flat exposure, index alignment, and causality. | Rising, falling, and constant prices have predictable outcomes. Changing only future prices must leave earlier signals unchanged. |
| `test_performance.py` | Protect documented return, risk, drawdown, and optional-metric definitions; handle flat portfolios and invalid requests. | A five-row portfolio has independently calculated mean, sample variance, peak drawdown, and position-change returns. Partial/zero allocation cases verify consistent compounding and pure stake comparisons. |
| `test_data_loading.py` | Protect inputs, validation boundaries, explicit adjusted prices, and provider normalization/errors. | Tests exercise 199/200 rows and missing values below, at, and above 5%; fake responses cover flat/MultiIndex columns and verify `auto_adjust=True`. |
| `test_cli.py` | Select exposure mode, expose truthful exit status, and save one input snapshot. | Offline fakes cover full/partial/failed grids, result and snapshot export errors, real `__main__` exit codes, help, mode forwarding, and snapshot paths/hash reporting. |
| `test_backtester.py` | Preserve parameter forwarding, ranking, failure reports, accounting integration, and CSV exports. | Controlled portfolios supply independent expectations; partial/all-failed grids preserve failure details; exports use temporary directories. |
| `test_data_snapshot.py` | Preserve shared acquisition, per-strategy isolation, explicit refresh, and reproducibility artifacts. | Provider call counts protect cache behavior; mutation cases protect copies; exported metadata/hash match exact saved bytes. |

## Accounting regressions

The original expected-failure tests now run as ordinary passing regressions.
They protect starting capital, first long/short entry fees, nonmutating stake
comparisons, and finite sparse-downside metrics. New cases check partial and zero
allocations, consistent equity and metrics, invalid funding and portfolio inputs,
and parity between the strategy and analyzer metric paths.

Unsigned (`uint8`) signal regressions isolate entry and exit costs with flat
prices in both exposure modes, at full and half allocation. Hand-computed
equity paths ensure closing a long position charges one unit of turnover,
without unsigned subtraction wrapping to 255. Original signals remain intact.

Default proportional exposure uses a constant fraction of current equity: with starting capital 100 and
stake 50, market moves of +20% then -10% produce returns of +10% and -5%, ending
at 104.50 before costs. The integration tests verify these literal outcomes,
including total return and drawdown, rather than comparing two implementations
that could share the same error. Fixed cash exposure instead earns cash PnL
from the unchanged stake: the same 100/50 example ends at 105. Tests distinguish
the modes, verify source/target reconstruction for comparisons, and reject
fixed cash exposure that exceeds prior equity.

The first portfolio row is a zero-return starting observation and is included
in the 252-period arithmetic annualization convention. Undefined sample
volatility (fewer than two observations) and ratios with zero denominators
return zero. Sparse Sortino uses this same rule for negative observations.
Tests verify the agreed conventions; they do not claim those ratios are
statistically informative for short samples.

Strict xfail support remains configured for future explicitly documented defects;
it is not needed for these resolved cases. Never add an expected-failure marker
merely to make a newly introduced regression pass. See
[known issues](../docs/KNOWN_ISSUES.md) for remaining limitations.

## Run and data regressions

Partial success is not CLI success: both requested grids and their exports must
complete for exit 0. Tests exercise partial and complete failures, export errors,
and the real script entry point without network calls. Successful subsets remain
available, and snapshot export runs exactly once after both grids.

[BUG-0002](../docs/bugs/BUG-0002-parameter-metric-collision.md) regressions reject
parameters that collide with any calculated metric, including volatility and
requested optional metrics. All-failed and mixed grids verify failure counts,
unique columns, independently calculated returns/ranking, CSV exports, and
snapshot failure metadata. A rejected first entry must not hide valid parameter
columns. Unrequested optional metric names remain usable as custom parameters.

Cache tests use explicit fake prices to verify one acquisition across multiple
grids, fresh copies per strategy, cached failures, explicit refresh/key changes,
and metadata matching the saved CSV's SHA-256. Loader tests assert adjusted-price
requests rather than assuming the provider's current default. These tests do
not require Yahoo availability or assume future downloads are immutable.

## Adding a test

Never delete, skip, or weaken existing assertions to make tests pass. Do not
use skip/xfail markers, deselect tests, relax tolerances, drop boundary cases,
or replace precise expectations to hide a failure. Fix the implementation.
Reuse existing fixtures and setup helpers where appropriate, but do not use a
production utility to compute the expected result for that same utility.

1. Name the observable behavior and state why it matters in the docstring.
2. Arrange the smallest deterministic inputs that exercise it. Use explicit dates
   and literal prices; avoid random or live market data.
3. Compute expectations independently of the method under test. Prefer literal
   expected values with a short explanation and `pytest.approx` for floating point.
4. Include a relevant boundary or failure case. Assert outputs and meaningful
   effects rather than private implementation details.
5. Use `tmp_path` for files. The autouse fixture blocks `yf.download` with a pytest
   failure; provider tests must replace it with an explicit fake. This guard
   targets the current provider entry point, not every possible network API.
6. Run the focused test, the complete suite, and Ruff checks before handoff.

Update this description and the linked known issues when their behavior changes.
