# Context optimizer — `agentmeshai.context_compression`

Compresses oversized tool-result text before it reaches the model, using
the vendored [CompactAI](https://github.com/SuhaibHasan/CompactAI)
`context_optimizer` package for classification and compression. This page
covers how it's wired into the [agent loop](agent.md) and
[replay](event-log.md); for the compression rules themselves (what counts
as "pytest" or "stacktrace" output, what the rule-based compressors
preserve verbatim, how the LLM fallback works), see the vendored
package's own docstrings in `context_optimizer/`.

## Turning it on

```python
from agentmeshai.agent import Agent
from agentmeshai.context_compression import ContextOptimizer

optimizer = ContextOptimizer(
    metrics_path="runs/run-a-metrics.jsonl",
    client=anthropic_client,  # optional: only used for the LLM-fallback path
)

agent = Agent(config, registry, client=anthropic_client, context_optimizer=optimizer)
```

Omitting `context_optimizer` (the default, `None`) leaves every tool
result untouched — on/off is a per-run constructor argument, the same way
`cache` or `approval_manager` are, never a hardcoded behavior.
[`Orchestrator`](orchestrator.md) takes the same argument and shares one
optimizer (and metrics file) across every node it builds with the default
agent factory.

## What gets compressed, and when

Every tool result — success or error — passes through
`ContextOptimizer.compress()` exactly once, at the moment
[`Agent._handle_tool_use`](agent.md) turns it into the `tool_result`
content block appended to the conversation. Text under the
classifier's 500-token threshold, or already-short-enough content,
passes through unchanged. Oversized `pytest`- or `stacktrace`-classified
text goes through CompactAI's deterministic rule-based compressors;
oversized `unknown`-classified text goes through the LLM fallback only if
a `client` was configured, otherwise it is left untouched rather than
guessed at.

Prompt-cache placement (`place_cache_control` / `place_system_cache_control`,
reused as-is from CompactAI) is applied separately, in
`Agent._call_model`, to the current message list on every call — it's a
pure function of the messages already there, so there's nothing to record
for it the way there is for compression.

## Why compression happens once per result, not every turn

CompactAI's own documented usage (`optimizer.prepare()`) rescans the
*entire* growing message history on every turn, memoizing compressed
output in a process-local cache so a historical block isn't literally
recompressed every time (see that project's README, "How the number
moved" — that cache exists because of a real, previously-shipped bug
where recompression broke Anthropic's prompt cache turn to turn).

This integration sidesteps that problem a different way: each tool result
is compressed exactly once, when it's created, and the compressed text is
what's in `messages` from then on — nothing ever re-visits it. That's
simpler than memoizing, and it avoids a sharper problem memoization alone
doesn't solve: the LLM-fallback path is a real, non-deterministic model
call, invisible to this framework's [event log](event-log.md) unless
something makes it visible. See the next section.

## Replay

Every compression a **live** run performs is recorded as a
`CONTEXT_COMPRESSION` event — the same `(event type, input hash)` oracle
mechanism `ReplayLog` already uses for `LLM_CALL` and `TOOL_RESULT`, keyed
on `(classification.log_type, text)`. A **replayed** run serves the
recorded compressed text back instead of recomputing it, so:

- Rule-based compression (already deterministic) replays identically
  either way.
- The LLM-fallback path — a real call during a live run — never gets
  re-invoked during replay. It is exactly as replayable as an `LLM_CALL`
  or `TOOL_RESULT`, for the same reason: the recording is the source of
  truth, not a fresh non-deterministic call.

One consequence of this design is worth knowing before it surprises you:
**a recording made with the optimizer off has no `CONTEXT_COMPRESSION`
events**, so replaying it with the optimizer turned on raises
`ReplayMismatchError` — by design, consistent with this framework's
existing "a diverged replay fails loudly, never silently" philosophy (see
`event-log.md`). Replay a recording with the same optimizer on/off setting
it was made with; toggling it between record and replay is not a
supported combination.

## Metrics

Every `compress()` call — whether or not it actually compressed anything —
appends one JSON line to `metrics_path` (when one is configured):

```json
{"kind": "tool_compression", "timestamp": 1741200000.0, "run_id": "…", "tool_name": "run_tests", "log_type": "pytest", "tokens_before": 4200, "tokens_after": 310, "compressed": true}
```

This is deliberately a separate, simpler file from CompactAI's own SQLite
telemetry (`context_optimizer.telemetry`) — this integration never calls
that module. `tool_name` is the one thing CompactAI's own telemetry
cannot record (it operates on Anthropic message shapes, with no concept
of *this* framework's tool registry), which is exactly what makes a
run-level, per-tool breakdown possible here.

`kind: "tool_compression"` distinguishes these lines from the
`kind: "model_call"` lines a [`ModelRouter`](router.md) writes to the same
file when both are configured with the same `metrics_path` — one
run-level file, two independent things logging to it.

## Known limitations

- Everything CompactAI's own README documents as a limitation of
  `context_optimizer` itself still applies here — token counts are a
  `tiktoken` approximation (Anthropic doesn't publish a public tokenizer),
  and the LLM-fallback compressor's output is only as good as its system
  prompt's instruction-following on a given block.
- `run_command`'s own output truncation ([`tools.md`](tools.md)) and this
  compression layer are independent and both apply: truncation is a hard
  cap on worst-case size before anything else happens; compression then
  works within whatever wasn't truncated. Neither replaces the other.
- A real-API benchmark (real bug-fix task, optimizer on vs. off) has been
  run once — see [`../eval/README.md`](../eval/README.md) and
  `eval/agent_benchmark_results.json`: 94.9% fewer tokens, 88.9% lower
  cost, same outcome (bug fixed, verified independently). Read the
  caveats in that file before citing the number — it's one run, and
  getting a clean comparison surfaced two unrelated real issues
  (`apply_patch`'s strict diff matching, and both arms' tendency to
  re-verify a passing result instead of concluding) that are worth
  knowing about independent of the optimizer itself.
