# BUG-0009: Controller termination leaves its worker alive during restart

| Field | Value |
| --- | --- |
| ID | BUG-0009 |
| Status | resolved |
| Severity | high |
| Discovered | 2026-12-15 |
| Updated | 2026-12-15 |
| Component | Ralph process interruption and durable queue state |
| Tested revision | `c8f6789278a599d536bbf97d5f85562e340efe50` plus uncommitted runner on `feat-ralph-task-runner` |
| Affected revisions | New uncommitted runner; no released/default-branch runner implicated |
| Discovery source | Fresh independent review with a real subprocess signal probe |
| Related work | [Runner isolation contract](../RALPH.md#evidence-and-isolation); no GitHub issue |

## Summary and impact

Sending SIGTERM to the initial controller bypasses its child-process cleanup.
Its independently started worker remains alive while the controller exits and
releases the queue lock. Persisted queue state can still say `ready`, so another
invocation can start a worker that overlaps the survivor.

Severity is high: this violates the single-controller/worker isolation contract
and can permit concurrent edits in one task worktree. The review demonstrated
the process-lifetime defect; no library results or real project remote were
affected. It concerns new tooling under development.

## Expected behavior and contract

The [runner plan](../plans/ralph-task-runner.md) requires isolated sequential
work, durable interruption state, and explicit resume. Catchable termination
must clean up the active child group before releasing the lock and persist a
stopped condition. Restart must not silently interpret an interrupted active
queue as ready for another worker.

## Reproduction

The independent reviewer launched a real controller subprocess with an active
child, then sent SIGTERM to the controller. The child remained alive after the
controller exited. The structured assessment retained this finding with ID
`scripts/ralph_process.py:Processes.run:interruption-cleanup-and-single-controller`.
The macOS development environment uses Python 3.11.4. The real-signal tests in
[test_ralph_signals.py](../../tests/test_ralph_signals.py) are
`test_sigterm_cleans_worker_and_requires_explicit_resume` and
`test_sigkill_restart_stops_before_launching_another_worker`. Run:

```sh
poetry run pytest tests/test_ralph_signals.py -q
```

Before the fix both failed: the SIGTERM worker remained alive, and restart after
SIGKILL did not raise the required stop.

## Actual versus expected results

Observed: parent exited, child survived, and the released lock plus saved ready
state allowed an overlapping restart. Expected: terminate the active child group,
record stopped/interrupted state, and require explicit recovery before another
implementation starts. An uncatchable kill needs a separately documented
recovery boundary; it cannot be treated as successful graceful cleanup.

## Evidence and cause

The initial [process adapter](../../scripts/ralph_process.py) handled timeout
and `KeyboardInterrupt`, but had no SIGTERM handling. `start_new_session=True`
gave the child a separate process group; ordinary parent termination did not
stop it. This matches the review's real subprocess observation.

## Suggested resolution

Implemented: CLI SIGTERM becomes `KeyboardInterrupt`, which triggers group
SIGTERM, a two-second grace period, then SIGKILL cleanup. The controller persists
stopped state while retaining the lock. It saves `running` before doing work;
startup finding `running` or an active task clock stops and requires an answer.
Resume charges interrupted wall time and pauses the active clock without
resetting budgets.

SIGKILL cannot run cleanup. After an uncatchable kill, the operator must ensure
prior workers are stopped before answering and resuming. The startup guard
prevents automatic overlapping workers but cannot itself prove manual cleanup.

## Regression criteria

- [x] Real SIGTERM leaves no running worker from the terminated controller.
- [x] Restart after SIGKILL stops before launching another worker and requires
  explicit recovery.
- [ ] Existing timeout cleanup and attempt/time persistence remain intact.

## Resolution and verification

- Fix reference: [65ed8d18986731ada4dc3a4226707f52c72acb51](https://github.com/JayThadeshwar/strat-build-tool/commit/65ed8d18986731ada4dc3a4226707f52c72acb51).
- Regression tests: The two real-signal cases named above.
- Checks performed: Independent real subprocess signal probe reproduced the
  orphan. The focused command produced **2 failed** before the fix. Afterward,
  `poetry run pytest tests/test_ralph_signals.py tests/test_ralph_process.py
  tests/test_ralph_context.py -q` produced **15 passed**.
  Final verification passed; see the record below.
- Remaining limitations: SIGKILL/power-loss cleanup requires explicit recovery
  handling; no universal process-supervision guarantee is established.
- Availability: Committed on `feat-ralph-task-runner`; not merged or released.
- Final verification: [2026-12-15 quality and review record](../plans/ralph-task-runner.md#verification)
  covers the committed fix, including 374 passing tests and both strict Pylint
  scopes. Historical reproduction results above remain unchanged.

## History

- 2026-12-15: Independent review reproduced a live child surviving controller
  SIGTERM and identified overlapping-restart risk; implementation started.
- 2026-12-15: Added catchable-signal cleanup and durable running-state recovery;
  recorded failing then passing real-signal regressions.
- 2026-12-15: Resolved at `65ed8d18986731ada4dc3a4226707f52c72acb51` after
  final quality gates and independent review; branch remains unmerged.
