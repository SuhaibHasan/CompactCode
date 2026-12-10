# `Orchestrator` — multi-agent DAGs

`agentmeshai.orchestrator.Orchestrator` runs a graph of `TaskNode`s. Each
node is one agent with its own goal; edges are data dependencies — a
node's goal can interpolate the answer an upstream node produced. Nodes
whose dependencies are all satisfied run concurrently, on a thread pool.

Nothing here is a new primitive: this module is `Agent`, run many times
over a dependency graph, all writing into **one shared** `EventLog`. That's
deliberate, not incidental — a multi-agent run is only replayable if the
log holds the actual interleaving of every agent, not a pile of per-agent
logs that can't be reassembled in order.

## Building a graph

```python
from agentmeshai.models import AgentConfig
from agentmeshai.orchestrator import Orchestrator, TaskNode
from agentmeshai.guardrails import BudgetGuard

orchestrator = Orchestrator(
    budget_guard=BudgetGuard(max_cost_usd=2.00),  # a ceiling over the WHOLE run,
                                                    # on top of each agent's own
    approval_manager=None,       # share one across every node — see below
    max_workers=None,            # thread pool size; defaults to wave width
    event_log_path="runs/orchestration.jsonl",
    agent_factory=None,          # override to inject clients/caches/allowlists per node
)

orchestrator.add_task(TaskNode(
    id="research",
    agent_config=AgentConfig(name="research", model="claude-opus-5", ...),
    goal_template="Research multi-agent LLM frameworks.",
))

orchestrator.add_task(TaskNode(
    id="write",
    agent_config=AgentConfig(name="write", model="claude-opus-5", ...),
    goal_template="Write a summary of this: {research.output}",
    depends_on=["research"],   # required — see the placeholder rule below
))
```

`add_task()` returns `self`, so calls can be chained. `TaskNode.id` must be
unique — it's how dependencies and `{...}` placeholders refer to a node.

### `validate()`

```python
orchestrator.validate()   # also called automatically at the start of run()
```

Raises before any agent runs, on either:

- **`CycleError`** — the graph has a dependency cycle. `.cycle` carries the
  actual cycle path, and the message includes it (`a -> b -> c -> a`).
- **`UndefinedDependencyError`** — a node depends on, or interpolates, a
  node id that doesn't exist in the graph, **or interpolates a node it
  doesn't declare as a dependency**. The last one is stricter than it has
  to be on purpose: without a declared dependency, that node's answer
  isn't guaranteed to exist yet when the placeholder is substituted, and
  the failure would otherwise show up as a mysteriously blank goal at run
  time instead of a clear error before anything runs.

## `run()`

```python
results: dict[str, RunState] = orchestrator.run(
    shared_tool_registry,
    run_id=None,
    event_log=None,      # created if omitted — see the gotcha below
    replay_from=None,
)
```

Nodes run in **topological waves**: every node in a wave has all its
dependencies satisfied by earlier waves, and every node within a wave runs
concurrently. Before *every dispatch* — not just once per wave — the
global `budget_guard` is checked against the shared log's real total cost,
so a wide fan-out of independent nodes can't all launch blind and overshoot
the ceiling; the overshoot is bounded by whatever is already in flight when
the check trips (a call already issued can't be un-spent, which is the
most any check can promise).

A node that ends in anything but `COMPLETE` **blocks its dependents** —
they have no output to interpolate, so they simply aren't run and don't
appear in `results` at all. This includes a node that pauses on
`WAITING_APPROVAL`: no thread blocks waiting on a human, the orchestration
just moves on, and the paused node's dependents wait for a `resume()`.

```python
for node_id, state in results.items():
    print(node_id, state.status.value, state.final_answer)
# a node whose dependency never completed is simply absent from `results`
```

### Getting at the log to `resume()` later

`run()` returns only `dict[str, RunState]` — the `EventLog` it used isn't
part of that return value. You don't have to plan ahead, though:
`orchestrator.last_event_log` always holds the log most recently used by
`run()` or `resume()`, whether you supplied one or not:

```python
results = orchestrator.run(registry)   # no event_log= passed
# ... a node paused ...
resumed = orchestrator.resume(
    results, registry, {"gated": True},
    event_log=orchestrator.last_event_log,   # still available
)
```

Passing your own log explicitly still works the same way, and updates
`last_event_log` too — useful when you want a specific `run_id` or a
`path` for on-disk persistence:

```python
from agentmeshai.event_log import EventLog

log = EventLog("runs/orchestration.jsonl", run_id="my-run")
results = orchestrator.run(registry, event_log=log)
assert orchestrator.last_event_log is log
```

`last_event_log` is per-`Orchestrator` instance and gets overwritten by the
next `run()`/`resume()` call — grab a local reference (or keep using the
same `Orchestrator` object) if you need it after that.

## Approval gating across nodes

Pass **one** `ApprovalManager` to the `Orchestrator` constructor and it's
handed to every node's agent, so a paused call from any node in the graph
shows up in the same queue:

```python
from agentmeshai.guardrails import ApprovalManager

approval_manager = ApprovalManager()
orchestrator = Orchestrator(approval_manager=approval_manager)
# ... build the graph, run it ...

for pending in approval_manager.list_pending():
    print(pending.run_id, pending.tool_name, pending.params)
    # run_id here is "task:<node_id>" — see the note below
```

Internally, each node's agent runs with `run_id="task:<node_id>"`
(`Orchestrator._node_run_id`), which is also how `events_for()` pulls one
node's slice out of the shared log:

```python
node_events = orchestrator.events_for(log, "research")  # that node's events only
```

## `resume()`

```python
resumed = orchestrator.resume(
    results,                    # the dict run() returned
    shared_tool_registry,
    {"research": True},          # decision per paused node id
    event_log=log,               # REQUIRED — no default
    run_id=None,
    resolver_notes={"research": "approved by reviewer"},
)
```

`event_log` has **no default** — resuming into a fresh log would lose the
history the paused node needs to rebuild its conversation, so the call is
required to be explicit about which log this continues.

For each `(node_id, approved)` pair, `resume()` calls `Agent.resume(...)`
on that node — raising `KeyError` if the named node isn't currently
`WAITING_APPROVAL` — and then re-enters the graph: nodes that were blocked
on the now-resolved node's output are dispatched, exactly as in `run()`.
Nodes already `COMPLETE` are carried through untouched, not re-run.

**This is proven for same-process resumption** — the `results` dict you
pass in still holds live `RunState` objects with `.status` and `.events`
populated from the `run()` call. Resuming across a process restart works
at the *`Agent`* level (see [`agent.md`](agent.md#pausing-and-resuming) —
`Agent.resume()` only needs `run_state.events`, which can come from a
reload) but at the *`Orchestrator`* level there's no built-in helper that
reconstructs a `dict[str, RunState]` from a reloaded flat log — you'd need
to group events by `run_id` (`"task:<node_id>"`) and reconstruct each
node's `status`/`final_answer` yourself before calling `resume()`. Treat
that path as possible but DIY, not a tested, first-class API.

## Replay

```python
results = orchestrator.run(registry, event_log=fresh_log, replay_from="runs/orchestration.jsonl")
```

Every node reads the recording **independently** — a node whose call
sequence diverges from what was recorded raises
`ReplayDivergenceError`/`ReplayMismatchError` exactly as a standalone
`Agent` would (see [`agent.md`](agent.md#replay)), rather than silently
reading a different node's recorded responses.

## Failure handling

A node that raises (or is denied permission, or exhausts its own budget)
ends `FAILED` / `BUDGET_EXCEEDED` and — like a paused node — blocks its
dependents without stopping the rest of the graph: an unrelated branch
with no dependency on the failed node still runs to completion.
