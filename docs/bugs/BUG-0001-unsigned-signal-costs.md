# BUG-0001: Unsigned signals inflate exit transaction costs

| Field | Value |
| --- | --- |
| ID | BUG-0001 |
| Status | resolved |
| Severity | high |
| Discovered | 2026-12-15 |
| Updated | 2026-12-15 |
| Component | `TradingStrategy.execute_trades()` |
| Tested revision | Fixed version: `f2db6d4d317e7d5b35245f31f05eea61227a7bff` |
| Affected revisions | Uncommitted pre-fix accounting changes from the same session; no separate affected commit was recorded |
| Discovery source | User-supplied code review finding, independently reproduced locally |
| Related work | [PR #8](https://github.com/JayThadeshwar/strat-build-tool/pull/8) |

## Summary and impact

Valid unsigned `uint8` long/flat signals charged 255 units of exit turnover
instead of one. This materially understated equity in both exposure modes.
The severity is high because accepted custom-strategy inputs produced silently
incorrect accounting. Built-in SMA/EMA signed signals did not trigger this bug.
Returning floating-point signals was a workaround.

## Expected behavior and contract

The [execution contract](../ARCHITECTURE.md#strategy-extension-and-execution)
delays signals by one row and charges for the absolute change in unit exposure.
An executed transition from long (`1`) to flat (`0`) has turnover one.
Signal storage dtype must not multiply the fee.

## Reproduction

Environment verified on the fixed revision: macOS arm64, Python 3.11.4,
pandas 2.3.3, NumPy 2.3.4, pytest 8.4.2. No provider download is needed.
Run from the repository root:

```sh
poetry run python - <<'PY'
import pandas as pd
from base_strategy import TradingConfig, TradingStrategy

class UnsignedStrategy(TradingStrategy):
    def generate_signals(self):
        return pd.Series(
            [0, 1, 0] + [0] * 197,
            index=self.price_data.index,
            dtype="uint8",
        )

prices = pd.DataFrame({
    "date": pd.bdate_range("2024-01-01", periods=200),
    "close": [100.0] * 200,
})
for mode in ("proportional", "fixed_cash"):
    strategy = UnsignedStrategy(TradingConfig(
        initial_capital=1000, transaction_cost_bps=10, exposure_mode=mode,
    ))
    strategy.load_data(price_data=prices)
    strategy.execute_trades()
    print(mode, strategy.portfolio["portfolio_value"].iloc[-1])
PY
```

This now prints the correct values. The faulty values below were observed before
the fix in the working tree; do not treat the committed fixed revision as a
reproduction of the historical failure.

## Actual versus expected results

Constant prices, capital 1,000, full allocation, and 10-basis-point costs:

| Mode | Before fix (observed equity) | Expected and fixed equity |
| --- | --- | --- |
| proportional | 744.255 | 998.001 = 1000 × 0.999 × 0.999 |
| fixed_cash | 744.000 | 998.000 = 1000 − 1 − 1 |

Values are in the same currency units as initial capital. Floating-point
comparisons use `pytest.approx`; the examples have no price gains or losses.

## Evidence and cause

Shifting with `fill_value=0` preserved the unsigned dtype. Differencing the exit
wrapped `0 - 1` to 255 before the absolute value was taken. Before the fix, all
four newly added regression cases failed with unit exit return `-0.255` instead
of `-0.001`. This is verified arithmetic behavior, not a suspected cause.

## Suggested resolution

Convert signals to floating point for shifted positions before differencing.
Keep the original returned signals unchanged, including the portfolio signal
column. This is implemented in [base_strategy.py](../../base_strategy.py).

## Regression criteria

- [x] One long entry and exit each incur one unit of fees with flat prices.
- [x] Full and half allocation produce independently calculated equity paths
  in both exposure modes.
- [x] Initial cash, one-row signal delay, and later flat returns are preserved.
- [x] Original signals and the portfolio signal column retain their values/dtype.

## Resolution and verification

- Fix reference: [f2db6d4](https://github.com/JayThadeshwar/strat-build-tool/commit/f2db6d4d317e7d5b35245f31f05eea61227a7bff).
- Regression: `test_unsigned_signals_charge_one_entry_and_one_exit_fee` in
  [test_execution.py](../../tests/test_execution.py), four parameterized cases.
- Checks: `poetry run pytest tests/test_execution.py -k unsigned -q` passed
  all four cases again when this report was written. The fix handoff also
  recorded 220 passing tests and passing Ruff, lock, and diff checks.
- Remaining limitations: No live-provider rerun was needed for this arithmetic
  reproduction. General execution-model limitations remain documented elsewhere.
- Availability: Verified in the linked commit on
  `fix/backtest-accounting-and-foundation`; this report makes no merge/release claim.

## History

- 2026-12-15: Review finding reproduced; four regressions failed, then passed
  after the fix. Added this retrospective resolved report as the format example.
