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
    },
    "gemini": { "api_key_env": "GEMINI_API_KEY", "base_url": "https://generativelanguage.googleapis.com/v1beta/openai" },
    "groq": { "api_key_env": "GROQ_API_KEY", "base_url": "https://api.groq.com/openai/v1" },
    "together": { "api_key_env": "TOGETHER_API_KEY", "base_url": "https://api.together.xyz/v1" }
  },
  "model_provider_overrides": {
    "meta-llama/Llama-3.3-70B-Instruct-Turbo": "together"
  }
}
```

See [`router_settings.example.json`](../router_settings.example.json) for
the full file this is drawn from. `RouterSettings.from_file(path)` loads
this shape; `RouterSettings.from_dict(data)` builds it from a plain dict
directly (what `from_file` calls after `json.loads`). Every provider's
key is read from the named environment variable, lazily, only when a
call to that provider is actually about to happen — never hardcoded,
never logged. An unconfigured or disabled provider, or a model no prefix
table or `model_provider_overrides` entry recognizes, is a clear, typed
error, never a guess.

Note `"together"` above: it isn't one of the five built-in provider
names (see [Provider adapters](#provider-adapters) below) — it works
anyway, from this settings file alone, because it sets `base_url`. See
[Any OpenAI-compatible host, no code required](#any-openai-compatible-host-no-code-required).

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
  parameterized by `base_url` — real-world OpenAI, DeepSeek, Gemini
  (via its own OpenAI-compatibility endpoint), and Groq all share this
  exact wire format, so one adapter serves all four (and, per the next
  section, any other provider that does too). Uses the standard
  library's `urllib.request` for the HTTP call rather than adding a new
  third-party HTTP dependency; `http_post` is an injectable seam so tests
  never touch the real network.

`thinking`/`redacted_thinking` content blocks have no OpenAI equivalent
and are dropped when translating to that wire format — there is nothing
in OpenAI's response shape to round-trip them through. `read_image`'s
tool result (a `{"type": "image", ...}` content block — see
[`tools.md`](tools.md#read_imagepath)) isn't translated either yet: it
falls through to being JSON-stringified as ordinary tool-result content,
not converted to OpenAI's own `image_url` message shape. This predates
Gemini/Groq specifically — it's true for OpenAI and DeepSeek too — but
is worth knowing now that a vision-capable routed provider (Gemini) is a
mainstream option: `read_image` under a router is not yet a real
picture the model sees, only a routed-provider limitation, not an
Anthropic-direct one.

## Any OpenAI-compatible host, no code required

Five provider names get a working default `base_url` for free —
`anthropic`, `openai`, `deepseek`, `gemini`, `groq` — but naming a
provider one of these five is a convenience, not a requirement.
**Any other provider name that sets `base_url` in its settings gets an
`OpenAICompatibleAdapter` automatically**, the exact same class those
four non-Anthropic defaults already use. Together AI, Fireworks,
DeepInfra, OpenRouter, a self-hosted vLLM or Ollama endpoint — anything
speaking the OpenAI chat-completions wire format is a settings-file
entry away, never a code change. `router_settings.example.json`'s
`"together"` entry demonstrates exactly this.

Meta's own Llama API (`llama.developer.meta.com`) was retired in July
2026 — Groq is `"llama-"`'s built-in default host as of this writing
because it's fast and cheap, not because it's the only option or an
endorsement that outlasts this documentation. Swap `model_provider_overrides`
to point a Llama model id at `"together"`, `"fireworks"`, `"deepinfra"`,
or any other host instead — same mechanism, no code either way.

Only a provider with a genuinely different wire format (not OpenAI-
chat-completions-shaped — a native Gemini SDK call, raw AWS Bedrock,
etc.) still needs its own adapter class, registered via
`ModelRouter(adapter_factories={...})`. A provider with no `base_url` at
all and no named factory is a clear `ProviderNotConfiguredError`, never
a guess.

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
- **`OpenAICompatibleAdapter` is not yet verified against a real OpenAI,
  DeepSeek, Gemini, or Groq endpoint.** Its request/response translation
  is unit-tested against both plain-text and tool-call shapes using an
  injected fake transport (no real network in the test suite, per the
  build sequence's own instruction) — real-world API quirks any of these
  providers' actual services might have are not yet covered. Gemini's
  and Groq's exact base URLs and auth header shape were verified against
  each provider's own current documentation before being hardcoded as
  defaults, but the request/response translation itself hasn't been
  exercised against either service live.
- **`read_image`'s result isn't translated for a routed provider.** See
  [above](#any-openai-compatible-host-no-code-required) — it reaches an
  OpenAI-compatible model as stringified JSON, not a real image, even
  though Gemini (among others) could actually see it. Anthropic direct
  (no router) is unaffected — `agent.py`'s own image-rendering path
  doesn't go through this translation at all.
- **No streaming.** Same limitation the framework already has for
  Anthropic; routed providers inherit it too.
- **Meta's own Llama hosting is gone.** `"llama-"` defaults to Groq
  because Meta retired its Llama API in July 2026, not because Groq is
  uniquely correct — see [above](#any-openai-compatible-host-no-code-required)
  for swapping to a different host. Whichever third-party host is
  "best" (price, latency, model selection) will keep changing after this
  documentation is written; treat the default as a starting point, not
  an endorsement.
