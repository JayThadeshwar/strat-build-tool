# Approved event-driven execution task index

User approved issue #6 tasks1–3 on 2026-12-15, with stacked branches and no merge
wait. The [canonical plan](../plans/event-driven-execution.md) supersedes the
previous exploratory return-model proposal.

The completed [event-queue.json](event-queue.json) ran in order:

1. [Separate interfaces](event-strategy-interface.md).
2. [TradingState and audit ledger](event-trading-state.md).
3. [Next-open execution loop](event-execution-loop.md).

It used fresh agents, branches, gates and reviews for each task. The first base
was verified frequency-aware-metrics commit3388d01; subsequent bases were
verified published predecessor commits. Do not rerun the completed queue to
reconcile the original issue numbering.

## Original issue #6 completion status

| Task | Status | Evidence / remaining scope |
| --- | --- | --- |
| 1: Strategy interfaces | complete | `d7c95e8`, merged through PR #19. |
| 2: Trading state and audit ledger | complete | `72e6b1c`, merged through PR #20. |
| 3: Event execution loop | complete | `6c1568d`, merged through PR #21. |
| 4: Basic transaction costs | complete | Delivered by the ledger and event loop: actual signed quantity changes, proportional per-fill fees, cash/position updates and audit records. |
| 5: Native stop-loss execution | 5A locally implemented; controller verification/publication pending | [5A lifecycle](native-stop-lifecycle.md) supplies typed commands, policies, immutable context and audit. [5B execution](native-stop-execution.md) remains pending; native commands reject explicitly. The [agreed stop plan](../plans/native-stops.md) defines the choices. |
| 6: Worked stop-loss strategy | approved for Ralph; implementation pending | [Task6](mean-reversion-stop-strategy.md) follows native stops in the [new queue](native-stops-queue.json). |
| 7: Execution routing | implemented with revised design | Explicit ExecutionMode routing replaces the issue's proposed auto-detection. |

Task 4's original scope is complete; it needs no additional implementation or
Ralph task. Its fee formula and regression evidence are in the
[plan completion record](../plans/event-driven-execution.md#completion-record).
Fixed/minimum/tiered commissions, spreads, slippage, liquidity/partial fills,
market impact and borrowing/financing costs are separate possible enhancements.
Native stops, the worked strategy and robustness assessment remain future work;
issue #6 as a whole is not complete.
