# `Agent` — the single-agent loop

`agentmeshai.agent.Agent` is where the other modules meet: it drives a
conversation with the model, resolves tool calls through the registry,
cache, and executor, and submits to the guards before every step.
Everything it does is recorded to an `EventLog`, and that recording is
enough to replay the whole run without a single real call.

## Construction

```python
from agentmeshai.agent import Agent
from agentmeshai.models import AgentConfig

config = AgentConfig(
    name="researcher",
    model="claude-opus-5",
    system_prompt="You are a diligent researcher.",
    max_steps=10,
    max_cost_usd=1.50,               # any of these three may be None
    max_wall_clock_seconds=300.0,    # ("unlimited" — see max_iterations below)
    requires_approval_for=["send_email"],  # tool names gated behind approval
)

agent = Agent(
    config,
    tool_registry,
    client=None,                 # lazily builds anthropic.Anthropic() on first use if omitted
    allowed_tools=None,          # None = every registered tool is permitted
    cache=None,                  # a fresh ToolCache() if omitted
    event_log_path="runs/run.jsonl",
    max_tokens=16_000,           # DEFAULT_MAX_TOKENS
    max_iterations=50,           # DEFAULT_MAX_ITERATIONS — see below
    extra_request_params=None,   # merged into every request; opt into `thinking`, etc. here
    approval_manager=None,       # shared ApprovalManager, if you have one
    llm_max_retries=2,           # DEFAULT_LLM_MAX_RETRIES — see below
    llm_backoff_base_seconds=0.5,  # DEFAULT_LLM_BACKOFF_BASE_SECONDS
    stream_callback=None,        # set to print/consume text as it arrives — see below
)
```

`extra_request_params` is the intentional escape hatch for anything the
framework doesn't have an opinion about — `thinking`, `output_config`, and
so on — merged into every `messages.create(...)` call. This is also how you
opt into extended/adaptive thinking; see the note on thinking blocks below.

### `max_iterations`: a structural backstop, not a budget

`max_steps` / `max_cost_usd` / `max_wall_clock_seconds` can all be `None`
("unlimited"). `max_iterations` (default 50) cannot be disabled — it's a
hard ceiling on model calls in one run, checked *before* the budget check
on every iteration, so a config with every ceiling unset still terminates
against a model that keeps requesting tools. If it trips, the run ends the
same way a budget breach does: `status=BUDGET_EXCEEDED`, with
`event.payload["limit"] == "iterations"`.

### Transient model-call failures are retried; misconfigurations aren't

A rate limit (429), a 5xx server error, or a connection/timeout error from
either the direct Anthropic path or the router's `OpenAICompatibleAdapter`
is retried up to `llm_max_retries` times (default 2), sleeping
`llm_backoff_base_seconds * 2**attempt` between attempts — the same
category `SafeToolExecutor` already retries tool calls for, applied to
the model call itself. Each retry is logged as its own `LLM_CALL_RETRY`
event, between the request's `LLM_CALL` and whichever `LLM_CALL` response
finally answers it, so a recording shows exactly how many attempts a call
took.

A bad request, missing/invalid credentials, or a router refusal (e.g.
`ProviderOptInRequiredError`) is never retried — none of those change on
a second attempt, so retrying would only fail the same way, `llm_max_retries`
times slower. Exhausting every retry propagates exactly like any other
unexpected exception: caught by `run()`'s own outer handler and recorded
as `AGENT_ERROR` → `FAILED`, never silently swallowed.

Replay never retries — a replayed run serves recorded responses via
`ReplayLog`, and there is nothing transient about reading a JSONL file to
retry in the first place.

### Streaming a call's text as it arrives

Setting `stream_callback` makes the direct (non-routed) Anthropic path
issue each call via `client.messages.stream(...)` instead of `.create()`,
calling `stream_callback` with every text delta as it arrives and only
returning once the stream completes:

```python
agent = Agent(config, registry, client=client, stream_callback=print_without_newline)
state = agent.run("explain this function")
# print_without_newline was called once per chunk while the model was
# still generating; state.final_answer is the same complete string
# either way.
```

The response `Agent` logs, prices, retries, and hands to the next
iteration is identical to a non-streaming call's — streaming only adds an
incremental side-channel for a live UI, never changes what gets recorded
or replayed. `_call_with_retry` wraps the streaming call exactly like a
non-streaming one, so a rate limit or connection error mid-stream is
retried the same way.

Two things never stream, regardless of `stream_callback`: a call made
through a configured `router` (no `ProviderAdapter` has a streaming
counterpart to `.call()`) and a replayed call (`ReplayLog` serves a
complete recorded response, not a token stream) — both still return the
same normalized response, just without ever invoking the callback.

## `run()`

```python
state = agent.run(goal, run_id=None, *, replay_from=None, event_log=None)
```

Returns a `RunState` — never raises for an ordinary halt. A run stopped by
a guard comes back as a well-formed state (`BUDGET_EXCEEDED`, `FAILED`, or
`WAITING_APPROVAL`), not an exception; the only things that propagate are
`ReplayDivergenceError` / `ReplayMismatchError` (see [Replay](#replay)) and
genuinely unexpected exceptions, which are still caught and recorded as
`AGENT_ERROR` → `FAILED` rather than crashing the caller.

### What happens on every iteration

1. **Budget check.** `self.budget_guard.check(...)` against *this run's own*
   accumulated cost (not the log's total — see the note on shared logs
   below). On `BudgetExceededError`, its `.event_type` and `.to_payload()`
   are logged verbatim and the run ends with `status=BUDGET_EXCEEDED`.
2. **`LLM_CALL` (request), then the call, then `LLM_CALL` (response).**
   Logged before *and* after, so a crash mid-flight still leaves a trace of
   what was attempted. The response is priced automatically by the log's
   `CostTracker` and the cost is added to the run's own running total.
3. If the response's `stop_reason != "tool_use"`, the run completes:
   `state.final_answer` is set, `AGENT_COMPLETE` is logged, done.
4. Otherwise, for each `tool_use` block in the response:
   - `PermissionGuard.check(tool_name)` — on denial, `PERMISSION_DENIED` is
     logged and the run ends `FAILED`.
   - `TOOL_CALL` is logged.
   - The tool is resolved: cache first (unless the tool is gated — a cache
     hit must never stand in for a real approval), then
     `SafeToolExecutor.execute(...)`.
   - If the result is `requires_approval(result)`, an
     `ApprovalRequiredError` is built from it, `APPROVAL_REQUESTED` is
     logged, the request is enqueued on the `approval_manager` (if one was
     given), and **the run returns immediately** — `status=WAITING_APPROVAL`,
     nothing further executes.
   - Otherwise `TOOL_RESULT` is logged and the result is fed back into the
     conversation.
5. Loop back to step 1.

A minimal run's event sequence looks like:

```
AGENT_START -> LLM_CALL(request) -> LLM_CALL(response) -> AGENT_COMPLETE
```

One with a tool call in between:

```
AGENT_START -> LLM_CALL x2 -> TOOL_CALL -> TOOL_RESULT -> LLM_CALL x2 -> AGENT_COMPLETE
```

### Thinking blocks

If you enable thinking via `extra_request_params={"thinking": {"type": "adaptive"}}`,
`Agent` preserves `thinking` / `redacted_thinking` blocks byte-for-byte
across turns — the API requires them echoed back unchanged to the same
model. This is handled for you; nothing extra to opt into beyond turning
thinking on in `extra_request_params`.

### Model refusals

If a response's `stop_reason == "refusal"`, the run does **not** complete
successfully — a refusal is not a normal completion, and reporting it as
one (with whatever, possibly empty, text came back) would tell a caller
checking `.status` that the run succeeded when the model actually declined.
Instead:

```python
state = agent.run("do something the model declines")

state.status              # RunStatus.FAILED
state.final_answer        # None — never silently set to "" or partial text
state.events[-1].type     # EventType.MODEL_REFUSED
state.events[-1].payload  # {"steps": ..., "stop_details": {"category": ..., "explanation": ...} | None}
```

`stop_details` (category and explanation, when the API includes them) is
carried through unchanged; it's `None` when the response didn't set one.
A tool call that succeeded *before* the refusal still shows up as an
ordinary `TOOL_RESULT` in the event log — only the turn that refused is
treated specially.

### Tool results: text, or an image

A tool's `ToolResult.result` almost always becomes plain text (or
JSON-serialized data) in the `tool_result` block sent back to the model
— but one shape is recognized and rendered differently: a dict shaped
exactly as `{"type": "image", "media_type": "image/...", "data":
"<base64>"}` (what [`read_image`](tools.md#read_imagepath) returns)
becomes a real `image` content block instead of stringified base64
JSON, so the model actually looks at it rather than reading a wall of
text. Nothing about the tool contract changed to support this — any
tool can return this shape and get the same treatment; `read_image`
just happens to be the one this repository ships. Recognized purely by
the dict's own shape (a plain, JSON-serializable value, not a dedicated
type), so it round-trips through the event log and replay identically
to any other tool result — logging, caching, and replay never special-
case it. A configured [context optimizer](context-optimizer.md) skips
compressing it too: there is nothing to compress in an image's token
cost, which the API determines from pixel dimensions, not content
length.

## Pausing and resuming

A run that hits a gated tool returns with `status=WAITING_APPROVAL` and the
tool **never executed**. Resolve it with `agent.resume(...)`:

```python
resumed = agent.resume(
    paused_state,
    approved=True,             # or False
    resolver_note="looks fine",
    approval_manager=None,     # defaults to the agent's own
    event_log=None,            # supply a shared log if one is already in use
)
```

`resume()` raises `ValueError` if `run_state.status is not WAITING_APPROVAL`
— there's nothing to resume otherwise.

**The conversation is rebuilt from `run_state.events`, not held in memory
between calls.** This is deliberate: it means a paused run can be resumed
by a *different process* than the one that paused it, as long as that
process has the run's events — including after a reload from a JSONL
recording:

```python
from agentmeshai.event_log import EventLog

reloaded = EventLog.from_jsonl("runs/run.jsonl")
paused_state.events = reloaded.get_events(paused_state.run_id)
agent.resume(paused_state, approved=True)   # works — the whole conversation
                                             # comes from the events, not memory
```

If `approved=False`, the gated tool still never runs. Instead a **failed
tool result** naming the tool and the reviewer's note is fed back to the
model — the run continues rather than dying, so the model can explain why
it can't proceed or route around the refusal with a different tool. Both
grants and denials are logged as `TOOL_RESULT` (yes, even denials) so a
later `resume()` reconstructing the conversation always finds a matching
result for every `tool_use` — an unanswered `tool_use` is a request the
API rejects outright.

Approving one gated call does not open the gate generally: if the model
requests the same tool again later in the same run, it pauses again.

## Persistent sessions: `run_turn` / `resume_turn`

`run()`/`resume()` are built around exactly one run at a time, reconstructed
from its own recorded events — which is what makes a paused run resumable
from a different process, but also means each call only ever knows about
one run's own goal, not an ongoing multi-turn conversation. A chat session
(`agentmeshai.chat_mode.ChatSession`) needs the opposite trade: many turns,
one live conversation held in memory, no assumption that a later turn is
known in advance.

```python
messages: list = []
state = agent.run_turn(messages, "read config.py", run_id="turn-1")
# messages now holds this whole turn's exchange; pass the SAME list to
# the next turn to keep the conversation going.
state2 = agent.run_turn(messages, "now add a docstring to load()", run_id="turn-2")
```

`run_turn` mutates `messages` in place — appending the new user message
and everything the loop adds after it — rather than reconstructing a
conversation from `state.events` the way `run()` does. If a turn pauses
(`WAITING_APPROVAL`), resolve it with `resume_turn`, **not** `resume`:

```python
resumed = agent.resume_turn(messages, paused_state, approved=True)
```

`resume()` would reconstruct *only this turn's* conversation from its
events (starting from `run_state.goal`, exactly like a fresh `run()` would),
silently discarding every earlier turn a chat session already holds in
`messages`. `resume_turn` continues directly from the live list instead —
correct for a session that never leaves the same process, at the cost of
not supporting resume-from-a-different-process the way `resume()` does.
Both mutate `messages` in place, and both handle multiple pauses within
one turn correctly (call `resume_turn` again with whatever state the
previous call returned, if it's still `WAITING_APPROVAL`).

There is no `replay_from` for either method — a chat session's whole
point is that its later turns aren't a fixed, reproducible script the way
a `run()`'s single goal is.

### Mid-turn interruption: `cancel_check`

Both methods take an optional `cancel_check: Callable[[], Optional[str]]`,
consulted once per iteration of the turn's own loop — before the next
model call, never mid-flight of one already in progress, so a tool call
that has started (an `apply_patch`, a `run_command`) always finishes
rather than being cut off partway through:

```python
def cancel_check() -> Optional[str]:
    return "stop and check the tests first" if something_changed else None

state = agent.run_turn(messages, "refactor auth.py", cancel_check=cancel_check)
if state.status is RunStatus.INTERRUPTED:
    print(state.pending_message)  # "stop and check the tests first"
```

Returning a non-`None` string means "stop now, and here's what should
happen next": the run halts with `status=RunStatus.INTERRUPTED` and that
string on `state.pending_message`, rather than continuing to the next
step. `messages` (mutated in place, as always) reflects exactly the
completed work up to that point — nothing for the step that never ran.
Neither `run_turn`/`resume_turn` start the next turn themselves; that's
the caller's job (see `compy chat`'s own REPL,
[`chat-mode.md`](chat-mode.md#mid-run-interruption)). Omit `cancel_check`
(the default) for a turn that can't be interrupted mid-flight, exactly as
before this parameter existed — `run()`/`resume()` never accept one at
all, so task mode, scan mode, fix mode, and `Orchestrator` can never
produce `RunStatus.INTERRUPTED`.

See [`chat-mode.md`](chat-mode.md) for the session wrapper built on top of
these two methods.

## Replay

```python
state = agent.run(goal, replay_from="runs/run-a.jsonl")
```

Every model and tool call in the run is served from the recording via a
`ReplayLog` — the run reproduces the original's status, final answer,
event sequence, and cost with **zero** calls to the real client.
`ReplayDivergenceError` / `ReplayMismatchError` (see
[`event-log.md`](event-log.md#replay)) propagate straight out of `run()`,
ahead of the generic exception handler — a diverged replay is a broken
premise, not an ordinary run outcome, and must never be silently recorded
as `AGENT_ERROR` and swallowed.

### The replaying `Agent` must be configured identically

The input hash covers the *whole request* — `model`, `max_tokens`,
`system`, `messages`, `tools`, and anything in `extra_request_params` —
not just the goal. Two `Agent`s built from the same `AgentConfig` and
`ToolRegistry` but constructed with a different `max_tokens` (or any other
request-shaping argument) will build different requests for what looks
like "the same" call, and replay raises `ReplayMismatchError` — correctly,
since it genuinely isn't the same recorded call:

```python
# Recorded with max_tokens=256:
Agent(config, registry, max_tokens=256, event_log_path=path).run(goal)

# Replaying with the default (16_000) instead of 256 raises
# ReplayMismatchError on the very first call, even though the goal,
# config, and registry all look identical:
Agent(config, registry, client=exploding_client).run(goal, replay_from=path)  # WRONG

# Match every argument that shapes the request:
Agent(config, registry, client=exploding_client, max_tokens=256).run(goal, replay_from=path)  # correct
```

This was caught against a genuine recording from the real API, not the
fake client used in the rest of the test suite — replay strictness doesn't
distinguish "a meaningful behavioral difference" from "a construction
argument I forgot to copy," and treats both as a mismatch. That's the
correct, conservative choice, but it does mean matching the original
`Agent`'s construction arguments is part of what "the same run" means.

## Running inside an `Orchestrator`

`run()` and `resume()` both accept `event_log=` precisely so multiple
agents can share one log — this is how `Orchestrator` works, and it's why
budget accounting is careful to use *the run's own* accumulated cost rather
than the shared log's grand total: charging one agent for another agent's
spend would halt it for work it never did. See
[`orchestrator.md`](orchestrator.md).
