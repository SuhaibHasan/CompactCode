# Event log, cost tracking, and replay

`agentmeshai.event_log` is the module everything else in the framework is
built around. Every agent writes to it; guardrail breaches are shaped to be
logged into it unchanged; and the replay/divergence model here is the
framework's main differentiator.

## `Event` and `EventType`

Every `Event` (defined in `models.py`) is immutable-in-practice — you build
one and append it — and carries:

| Field | Meaning |
|---|---|
| `type` | An `EventType` member (below) |
| `agent_name` | Which agent produced it |
| `payload` | Event-specific data, a plain JSON-safe dict |
| `id` | Auto-generated UUID |
| `timestamp` | Auto-generated, UTC |
| `parent_event_id` | Optional — links a result back to the call that produced it |
| `run_id` | Which run this belongs to — stamped by `EventLog.append` if not already set |
| `seq` | Monotonic sequence number, assigned by `EventLog.append` |

`EventType` has eleven members:

```
LLM_CALL              TOOL_CALL              TOOL_RESULT
APPROVAL_REQUESTED    APPROVAL_GRANTED       APPROVAL_DENIED
PERMISSION_DENIED     AGENT_START            AGENT_COMPLETE
AGENT_ERROR           BUDGET_EXCEEDED
```

`agent.py` emits `LLM_CALL` twice per model call — once before dispatch
(`payload["phase"] == "request"`), once after
(`payload["phase"] == "response"`) — so a crash mid-flight still leaves a
trace of what was attempted.

## `EventLog`

```python
from agentmeshai.event_log import EventLog
from agentmeshai.models import Event, EventType

log = EventLog("runs/run-a.jsonl", run_id="run-a")   # path=None for in-memory only

log.append(Event(
    type=EventType.AGENT_START,
    agent_name="researcher",
    payload={"goal": "find the answer"},
))

log.get_events()             # every event, in sequence order
log.get_events("run-a")      # scoped to one run_id
log.total_cost_usd           # running total across every priced LLM_CALL
len(log)                     # event count
```

`append()`:

- assigns the next monotonic `seq` (unless the event already has one, as
  when loading a recording),
- stamps `run_id` from the log's own `run_id` if the event doesn't carry one,
- **prices** the event if it's an `LLM_CALL` carrying `model` /
  `input_tokens` / `output_tokens` (see [Cost tracking](#cost-tracking)
  below),
- and — if the log has a `path` — appends the JSON-serialized event to that
  file and flushes immediately, so a crash mid-run doesn't lose what
  already happened.

`append()` is thread-safe: an internal lock covers sequence assignment, the
in-memory list, and the file write as one step. This is what lets an
`Orchestrator` share a single log across agents running concurrently in
different threads without corrupting sequence numbers or interleaving
partial writes.

### Persisting and reloading

```python
log.to_jsonl("runs/snapshot.jsonl")     # full, clean snapshot (overwrites)
reloaded = EventLog.from_jsonl("runs/snapshot.jsonl")
```

`from_jsonl` restores each event's already-computed cost rather than
recomputing it — reloading a log never double-counts spend — and the
returned log holds no file handle, so appending to it can never write back
into the file it was loaded from.

## Cost tracking

`CostTracker` carries a per-token pricing table, seeded from
`DEFAULT_PRICING` (Opus 5, Opus 4.8, Sonnet 5, Sonnet 4.6, Haiku 4.5, plus
approximate entries for the non-Anthropic models a `ModelRouter`
(`agentmeshai.router`) may route to — GPT-4o, DeepSeek, Gemini, and
Groq-hosted Llama — edit or extend it, it's a plain dict of
`{"input": ..., "output": ...}` per-token prices):

```python
from agentmeshai.event_log import CostTracker

tracker = CostTracker()
tracker.estimate("claude-opus-5", input_tokens=1_000_000, output_tokens=1_000_000)
# -> 30.0  ($5/$25 per million tokens)

tracker.set_pricing("my-finetune", input_price=1e-6, output_price=2e-6)
```

Model ids resolve by exact match first, then by **longest matching
prefix** — `claude-haiku-4-5-20251001` resolves to the `claude-haiku-4-5`
entry without a separate registration. A model with no pricing entry
raises `UnknownModelError` rather than being priced at zero — silently free
calls would defeat the point of a cost-based `BudgetGuard`.

`EventLog` owns one `CostTracker` (share one across logs via the
`cost_tracker=` constructor argument if you want a running total across
several logs).

## Replay

The recording convention is deliberately small: a priced/answerable
event's payload carries `input_hash` (the hash of the call's inputs) and
`response` (what the call returned). `ReplayLog` loads a recording, indexes
it by `(EventType, input_hash)`, and serves responses back on request —
short-circuiting the real call entirely.

```python
from agentmeshai.event_log import ReplayLog, hash_input

replay = ReplayLog("runs/run-a.jsonl")   # on_exhaustion="raise" by default
input_hash = hash_input({"model": "claude-opus-5", "prompt": "..."})
replay.get_recorded_response(EventType.LLM_CALL, input_hash)
```

`hash_input` is `md5` over `json.dumps(data, sort_keys=True)` — recursively
stable under dict key reordering, so two logically identical inputs always
hash the same regardless of construction order.

### Two distinct failure modes, two distinct errors

| Situation | Error |
|---|---|
| The call's inputs match **nothing** in the recording — the current code made a call the recorded run never made | `ReplayMismatchError` |
| The call's inputs match a recorded key, but **every** response recorded for it has already been served — the current code makes this call *more often* than the recorded run did | `ReplayDivergenceError` |

`ReplayDivergenceError` carries structured attributes, not just a message —
`run_id`, `seq` (the last recorded event for that key), `event_type`,
`input_hash`, `recorded_count`, `requested_count` — so you can locate
exactly where in the recording the two runs parted ways.

Both are strict by default: a diverged or mismatched replay **raises**
rather than silently falling back to a real call or repeating a stale
response. Pass `on_exhaustion="repeat_last"` to `ReplayLog(...)` to opt into
the old lenient behavior (repeat the final recorded response) — it's an
explicit choice, never the default.

```python
from agentmeshai.event_log import ReplayDivergenceError, ReplayMismatchError

try:
    response = replay.get_recorded_response(EventType.LLM_CALL, input_hash)
except ReplayDivergenceError as err:
    print(f"diverged at seq={err.seq}: recorded {err.recorded_count}, "
          f"asked for it {err.requested_count} times")
```

### Where this shows up in `Agent` and `Orchestrator`

`Agent.run(goal, replay_from="runs/run-a.jsonl")` and
`Orchestrator.run(registry, replay_from=path)` both consume a `ReplayLog`
internally — every model and tool call in the run is served from the
recording, so the whole run reproduces without a single real call, and a
`ReplayDivergenceError` propagates straight out of `run()` rather than
being swallowed as an ordinary failure. See [`agent.md`](agent.md#replay)
and [`orchestrator.md`](orchestrator.md#replay).
