# Model router — `agentmeshai.router`

Sits between the agent loop and the actual model call, choosing which
provider/model handles each one. Config-driven, with a manual per-run
override, and a hard refusal (never a silent fallback) for any provider
marked as needing an explicit opt-in.

## Turning it on

```python
from agentmeshai.agent import Agent
from agentmeshai.router import ModelRouter, RouterSettings

settings = RouterSettings.from_file("router_settings.example.json")
router = ModelRouter(settings, metrics_path="runs/run-a-metrics.jsonl")

agent = Agent(config, registry, router=router)
```

Omitting `router` (the default, `None`) leaves an agent talking directly
to its own `client` exactly as before routing existed —
[`Orchestrator`](orchestrator.md) takes the same argument and shares one
router (and metrics file) across every node it builds with the default
agent factory.

**With a router configured, `AgentConfig.model` is not consulted at all.**
The router's own `default_model` decides, unless the run sets
`AgentConfig.model_override` — the "manual override" mechanism: set it to
force a specific model for this run regardless of the router's default.
Without a router, `model_override` is ignored and `AgentConfig.model`
behaves exactly as it always has.

## Settings file

```json
{
  "default_model": "claude-sonnet-5",
  "providers": {
    "anthropic": { "api_key_env": "ANTHROPIC_API_KEY" },
    "openai": { "api_key_env": "OPENAI_API_KEY", "base_url": "https://api.openai.com/v1" },
    "deepseek": {
      "api_key_env": "DEEPSEEK_API_KEY",
      "base_url": "https://api.deepseek.com/v1",
      "requires_opt_in": true,
      "opt_in_env": "AGENTMESHAI_ALLOW_DEEPSEEK",
      "hosting_notice": "DeepSeek hosts inference outside the US."
    }
  }
}
```

`RouterSettings.from_file(path)` loads this shape; `RouterSettings.from_dict(data)`
builds it from a plain dict directly (what `from_file` calls after
`json.loads`). Every provider's key is read from the named environment
variable, lazily, only when a call to that provider is actually about to
happen — never hardcoded, never logged. An unconfigured or disabled
provider, or a model no prefix table or `model_provider_overrides` entry
recognizes, is a clear, typed error, never a guess.

## The non-US-hosted opt-in gate

A provider with `requires_opt_in: true` is refused — loudly, with the
reason from `hosting_notice` and the exact environment variable to set —
unless `opt_in_env` is set to a truthy value (`1`/`true`/`yes`/`on`) at
call time. This is a **refusal, not a fallback**: `ModelRouter.call()`
raises `ProviderOptInRequiredError` rather than silently trying a
different provider. The example settings above mark `deepseek` this way;
mark any other non-US-hosted provider the same way.

## Provider adapters

Every adapter implements one method — `call(*, model, max_tokens, system,
messages, tools, extra) -> dict` — returning the same canonical shape
`agentmeshai.router.normalize_anthropic_response` has always produced:
`{"content", "stop_reason", "stop_details", "model", "usage"}`. The agent
loop consumes exactly that shape regardless of which adapter produced it,
so adding a new provider means writing one adapter, nothing else in the
loop changes.

- **`AnthropicAdapter`** — the reference provider; a thin wrapper around
  `client.messages.create()`.
- **`OpenAICompatibleAdapter`** — real, tested request/response
  translation (Anthropic's `tool_use`/`tool_result` content blocks to and
  from OpenAI's `tool_calls`/`role: "tool"` messages; tool schemas to
  OpenAI's function-calling format; `finish_reason` to `stop_reason`),
  parameterized by `base_url` — real-world OpenAI and DeepSeek share this
  exact wire format, so one adapter serves both. Uses the standard
  library's `urllib.request` for the HTTP call rather than adding a new
  third-party HTTP dependency; `http_post` is an injectable seam so tests
  never touch the real network.

`thinking`/`redacted_thinking` content blocks have no OpenAI equivalent
and are dropped when translating to that wire format — there is nothing
in OpenAI's response shape to round-trip them through.

## Metrics

Every `call()` appends one JSON line to `metrics_path` (when configured):

```json
{"kind": "model_call", "timestamp": 1741200000.0, "run_id": "…", "model": "claude-sonnet-5", "provider": "anthropic"}
```

Point a router's `metrics_path` at the same file as a
[`ContextOptimizer`](context-optimizer.md)'s to get one run-level file
covering both what got compressed and which model handled each call —
`kind` tells the two kinds of line apart.

## Known limitations

- **No framework-level retry across providers.** A failed call to one
  provider is not automatically retried against another — that would be
  a silent behavior change to what "the router chose" means. Retry
  policy per provider is left to the adapter (`AnthropicAdapter` gets
  the Anthropic SDK's own built-in retries; `OpenAICompatibleAdapter`
  has none of its own).
- **`OpenAICompatibleAdapter` is not yet verified against a real OpenAI
  or DeepSeek endpoint.** Its request/response translation is unit-tested
  against both plain-text and tool-call shapes using an injected fake
  transport (no real network in the test suite, per the build sequence's
  own instruction) — real-world API quirks either provider's actual
  service might have are not yet covered.
- **No streaming.** Same limitation the framework already has for
  Anthropic; routed providers inherit it too.
