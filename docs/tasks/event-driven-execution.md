# Approved event-driven execution task index

User approved issue #6 tasks1–3 on 2026-12-15, with stacked branches and no merge
wait. The [canonical plan](../plans/event-driven-execution.md) supersedes the
previous exploratory return-model proposal.

Execute [event-queue.json](event-queue.json) in order:
1. [Separate interfaces](event-strategy-interface.md).
2. [TradingState and audit ledger](event-trading-state.md).
3. [Next-open execution loop](event-execution-loop.md).

Fresh agents, branches, gates and reviews apply to each task. First base is
verified frequency-aware-metrics commit3388d01; subsequent bases are verified
published predecessor commits. Native stops and robustness assessment are later.
