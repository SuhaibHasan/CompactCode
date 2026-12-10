"""Chooses which provider/model handles each model call.

:class:`ModelRouter` sits between the agent loop and the actual API call,
the same way :class:`~agentmeshai.context_compression.ContextOptimizer`
sits between a tool result and the conversation. Passing a router to
:class:`~agentmeshai.agent.Agent` (or
:class:`~agentmeshai.orchestrator.Orchestrator`) turns routing on; omitting
it (the default, ``None``) leaves an agent talking directly to its own
``client`` exactly as before routing existed — on/off is a per-run
constructor argument, never hardcoded.

Every provider adapter (:class:`AnthropicAdapter`,
:class:`OpenAICompatibleAdapter`) returns the same canonical response shape
— ``{"content", "stop_reason", "stop_details", "model", "usage"}``, the
exact dict :func:`normalize_anthropic_response` has always produced — so
the agent loop never needs to know which provider actually answered a
call. Adding a new provider means writing one adapter with a `call()`
method in that shape; nothing else in the loop changes.

Non-US-hosted providers (DeepSeek is the example the build sequence names,
but this applies to any provider a :class:`ProviderSettings` marks
``requires_opt_in``) are refused, loudly, unless their own opt-in
environment variable is set to a truthy value — never silently routed to
a different provider instead. Every provider's API key is read from an
environment variable named in settings; the key itself is never logged,
and no provider is even constructed (let alone called) until it is
actually needed.

**Any OpenAI-wire-compatible host works from settings alone, with no new
adapter to write.** :data:`DEFAULT_ADAPTER_FACTORIES` names five
providers as a convenience (``anthropic``, ``openai``, ``deepseek``,
``gemini``, ``groq``) — but a provider entry under any other name that
sets ``base_url`` gets an :class:`OpenAICompatibleAdapter` automatically,
the same one those five (other than ``anthropic``) already use. Together
AI, Fireworks, DeepInfra, OpenRouter, a self-hosted vLLM/Ollama endpoint
— anything speaking the OpenAI chat-completions wire format — is a
settings-file entry, not a code change. A provider needing a genuinely
different wire format (a native, non-OpenAI-shaped API) still needs its
own adapter, registered via ``adapter_factories``.
"""

from __future__ import annotations

import json
import os
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Protocol, Union

__all__ = [
    "AnthropicAdapter",
    "ModelRouter",
    "OpenAICompatibleAdapter",
    "ProviderAdapter",
    "ProviderCredentialsMissingError",
    "ProviderDisabledError",
    "ProviderNotConfiguredError",
    "ProviderOptInRequiredError",
    "ProviderSettings",
    "RouterError",
    "RouterSettings",
    "UnknownModelProviderError",
    "normalize_anthropic_response",
    "provider_for_model",
]


# --------------------------------------------------------------------------
# Errors
# --------------------------------------------------------------------------


class RouterError(Exception):
    """Base class for every routing failure."""


class UnknownModelProviderError(RouterError):
    """Raised when a model name matches no known or configured provider."""


class ProviderNotConfiguredError(RouterError):
    """Raised when a provider has no entry in the router's settings."""


class ProviderDisabledError(RouterError):
    """Raised when a configured provider's ``enabled`` flag is ``False``."""


class ProviderOptInRequiredError(RouterError):
    """Raised when a non-US-hosted provider is used without its opt-in flag.

    This is a refusal, not a fallback: the caller gets a clear, actionable
    error naming the flag to set, and the run does not silently continue
    against a different provider instead.
    """


class ProviderCredentialsMissingError(RouterError):
    """Raised when a provider's configured environment variable has no key.

    Never a fallback either, and never a network call with an empty or
    missing credential — a provider that needs a key and doesn't have one
    fails loudly, immediately.
    """


# --------------------------------------------------------------------------
# Settings
# --------------------------------------------------------------------------

_TRUTHY = {"1", "true", "yes", "on"}


def _is_truthy(value: Optional[str]) -> bool:
    return value is not None and value.strip().lower() in _TRUTHY


@dataclass
class ProviderSettings:
    """One provider's configuration.

    Attributes:
        name: Provider identifier (e.g. ``"anthropic"``, ``"openai"``,
            ``"deepseek"``, ``"gemini"``, ``"groq"``, or any other name —
            see :class:`ModelRouter`'s generic OpenAI-compatible fallback
            for a name with no built-in adapter factory). Matches the key
            it's stored under in :attr:`RouterSettings.providers`.
        enabled: Whether this provider may be routed to at all. A provider
            absent from settings and one present-but-disabled are both
            refusals, but a disabled provider gives a clearer error.
        api_key_env: Name of the environment variable holding this
            provider's API key. The key is read lazily, only when a call
            is actually about to be made, and never logged — only the
            variable's *name* ever appears in settings or error messages.
        base_url: Base URL for an OpenAI-compatible provider. Ignored by
            :class:`AnthropicAdapter`.
        requires_opt_in: Whether routing to this provider needs an
            explicit opt-in beyond just being enabled and having a key —
            for data residency / hosting disclosure reasons. Set this for
            any non-US-hosted provider.
        opt_in_env: Name of the environment variable that must be truthy
            (``1``/``true``/``yes``/``on``) for a call to proceed when
            :attr:`requires_opt_in` is set.
        hosting_notice: Human-readable reason shown when a call is refused
            for lacking opt-in — e.g. where the provider hosts inference,
            what that implies for data residency. A generic message is
            used when left blank.
    """

    name: str
    enabled: bool = True
    api_key_env: Optional[str] = None
    base_url: Optional[str] = None
    requires_opt_in: bool = False
    opt_in_env: Optional[str] = None
    hosting_notice: str = ""


@dataclass
class RouterSettings:
    """Config-driven routing policy: a default model and enabled providers.

    Attributes:
        default_model: Model used when a call carries no explicit
            override.
        providers: Provider settings by name.
        model_provider_overrides: Exact model name to provider name,
            checked before the built-in prefix table
            (:data:`DEFAULT_PROVIDER_PREFIXES`) — for a model id that
            doesn't fit the usual naming convention.
    """

    default_model: str
    providers: dict[str, ProviderSettings] = field(default_factory=dict)
    model_provider_overrides: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RouterSettings":
        """Build settings from a plain dict (the shape :meth:`from_file` loads).

        Args:
            data: A mapping with ``default_model`` and, optionally,
                ``providers`` (name to a dict of :class:`ProviderSettings`
                fields) and ``model_provider_overrides``.

        Returns:
            The parsed settings.
        """
        providers = {
            name: ProviderSettings(name=name, **cfg)
            for name, cfg in data.get("providers", {}).items()
        }
        return cls(
            default_model=data["default_model"],
            providers=providers,
            model_provider_overrides=dict(data.get("model_provider_overrides", {})),
        )

    @classmethod
    def from_file(cls, path: Union[str, Path]) -> "RouterSettings":
        """Load settings from a JSON file.

        Args:
            path: JSON file shaped like::

                {
                  "default_model": "claude-sonnet-5",
                  "providers": {
                    "anthropic": {"api_key_env": "ANTHROPIC_API_KEY"},
                    "deepseek": {
                      "api_key_env": "DEEPSEEK_API_KEY",
                      "base_url": "https://api.deepseek.com/v1",
                      "requires_opt_in": true,
                      "opt_in_env": "AGENTMESHAI_ALLOW_DEEPSEEK",
                      "hosting_notice": "DeepSeek hosts inference outside the US."
                    }
                  }
                }

        Returns:
            The parsed settings.
        """
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


#: Model-name prefix to provider name. Checked after
#: :attr:`RouterSettings.model_provider_overrides`, in insertion order.
#:
#: ``"llama-"`` defaults to ``"groq"`` because Meta itself no longer hosts
#: a Llama API to route to (retired July 2026) — Groq is the fastest,
#: cheapest well-known third-party host as of this writing, not the only
#: option. Point ``model_provider_overrides`` at a different provider name
#: (Together AI, Fireworks, DeepInfra, ...) to use another host instead;
#: see :mod:`agentmeshai.router`'s own module docstring for how little
#: that takes.
DEFAULT_PROVIDER_PREFIXES: dict[str, str] = {
    "claude-": "anthropic",
    "gpt-": "openai",
    "o1-": "openai",
    "o3-": "openai",
    "deepseek-": "deepseek",
    "gemini-": "gemini",
    "llama-": "groq",
}


def provider_for_model(
    model: str, *, prefixes: dict[str, str] = DEFAULT_PROVIDER_PREFIXES
) -> str:
    """Return the provider name a model id belongs to, by prefix match.

    Args:
        model: Model identifier, e.g. ``"claude-sonnet-5"``.
        prefixes: Prefix-to-provider table to check.

    Returns:
        The matching provider name.

    Raises:
        UnknownModelProviderError: If no prefix matches.
    """
    for prefix, provider in prefixes.items():
        if model.startswith(prefix):
            return provider
    raise UnknownModelProviderError(
        f"No provider recognizes model {model!r}. Known prefixes: "
        f"{sorted(prefixes)}. Add an entry to "
        f"RouterSettings.model_provider_overrides for a model id that "
        f"doesn't fit one of these."
    )


# --------------------------------------------------------------------------
# Anthropic response normalization (shared with the non-routed direct path)
# --------------------------------------------------------------------------


def normalize_anthropic_response(response: Any) -> dict[str, Any]:
    """Reduce an Anthropic Messages API response to the canonical dict shape.

    This is the canonical response shape every provider adapter targets:
    ``content``, ``stop_reason``, ``stop_details``, ``model``, ``usage``.
    Used both by :class:`AnthropicAdapter` and by
    :class:`~agentmeshai.agent.Agent`'s own direct-client path when no
    router is configured.

    Args:
        response: A Messages API response object.

    Returns:
        A JSON-safe dict in the canonical shape.
    """
    content: list[dict[str, Any]] = []
    for block in getattr(response, "content", []) or []:
        block_type = getattr(block, "type", None)
        if block_type == "text":
            content.append({"type": "text", "text": block.text})
        elif block_type == "tool_use":
            content.append(
                {
                    "type": "tool_use",
                    "id": block.id,
                    "name": block.name,
                    "input": dict(block.input or {}),
                }
            )
        elif block_type == "thinking":
            content.append(
                {
                    "type": "thinking",
                    "thinking": block.thinking,
                    "signature": block.signature,
                }
            )
        elif block_type == "redacted_thinking":
            content.append({"type": "redacted_thinking", "data": block.data})

    usage = getattr(response, "usage", None)
    stop_details = getattr(response, "stop_details", None)
    return {
        "content": content,
        "stop_reason": getattr(response, "stop_reason", None),
        "stop_details": (
            {
                "category": getattr(stop_details, "category", None),
                "explanation": getattr(stop_details, "explanation", None),
            }
            if stop_details is not None
            else None
        ),
        "model": getattr(response, "model", None),
        "usage": {
            "input_tokens": getattr(usage, "input_tokens", 0) if usage else 0,
            "output_tokens": getattr(usage, "output_tokens", 0) if usage else 0,
        },
    }


# --------------------------------------------------------------------------
# Provider adapters
# --------------------------------------------------------------------------


class ProviderAdapter(Protocol):
    """What every provider adapter implements.

    A `call()` that speaks whatever wire format its provider needs, and
    returns the canonical response dict — the one uniform interface the
    agent loop relies on, regardless of which provider is behind it.
    """

    def call(
        self,
        *,
        model: str,
        max_tokens: int,
        system: Optional[str],
        messages: list[dict[str, Any]],
        tools: Optional[list[dict[str, Any]]],
        extra: dict[str, Any],
    ) -> dict[str, Any]:
        """Issue one model call and return the canonical response dict."""
        ...


class AnthropicAdapter:
    """Adapter for the Anthropic Messages API — the reference provider.

    Attributes:
        api_key_env: Environment variable holding the API key. When unset,
            the Anthropic SDK's own default credential lookup applies
            (typically its own ``ANTHROPIC_API_KEY`` read).
    """

    def __init__(
        self,
        *,
        api_key_env: Optional[str] = None,
        client: Any = None,
    ) -> None:
        """Create the adapter.

        Args:
            api_key_env: Environment variable to read the key from.
            client: An already-constructed Anthropic client, for tests or
                to reuse one across adapters. Constructed lazily from
                ``api_key_env`` when omitted, so building this adapter
                never itself needs credentials.
        """
        self._api_key_env = api_key_env
        self._client = client

    def _resolve_client(self) -> Any:
        if self._client is not None:
            return self._client
        import anthropic  # imported lazily: no credentials needed to import

        if self._api_key_env:
            api_key = os.environ.get(self._api_key_env)
            if not api_key:
                raise ProviderCredentialsMissingError(
                    f"Environment variable {self._api_key_env!r} is not "
                    f"set; cannot call the Anthropic API."
                )
            self._client = anthropic.Anthropic(api_key=api_key)
        else:
            self._client = anthropic.Anthropic()
        return self._client

    def call(
        self,
        *,
        model: str,
        max_tokens: int,
        system: Optional[str],
        messages: list[dict[str, Any]],
        tools: Optional[list[dict[str, Any]]],
        extra: dict[str, Any],
    ) -> dict[str, Any]:
        """Issue one call to ``client.messages.create`` and normalize it."""
        client = self._resolve_client()
        request: dict[str, Any] = {
            "model": model,
            "max_tokens": max_tokens,
            "messages": messages,
        }
        if system is not None:
            request["system"] = system
        if tools:
            request["tools"] = tools
        request.update(extra)
        return normalize_anthropic_response(client.messages.create(**request))


# -- OpenAI-compatible wire format (shared by OpenAI, DeepSeek, and others) -

#: A POST callable, injectable so tests never touch the real network:
#: ``(url, headers, json_body) -> parsed_json_response``.
HttpPost = Callable[[str, dict[str, str], dict[str, Any]], dict[str, Any]]


def _default_http_post(
    url: str, headers: dict[str, str], body: dict[str, Any]
) -> dict[str, Any]:
    """POST JSON via the standard library — no third-party HTTP dependency."""
    data = json.dumps(body).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=data,
        headers={**headers, "Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.loads(response.read().decode("utf-8"))


def anthropic_messages_to_openai(
    system: Optional[str], messages: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Translate Anthropic-shaped messages into OpenAI chat-completions messages.

    Anthropic's ``tool_result`` content blocks become their own
    ``role: "tool"`` messages (OpenAI's convention); ``tool_use`` blocks on
    an assistant turn become that message's ``tool_calls``.
    ``thinking``/``redacted_thinking`` blocks have no OpenAI equivalent and
    are dropped — there is nothing in the OpenAI wire format to round-trip
    them through.

    Args:
        system: Anthropic-style system prompt, or ``None``.
        messages: Anthropic-shaped ``messages``.

    Returns:
        Messages in OpenAI's shape, system prompt first if given.
    """
    openai_messages: list[dict[str, Any]] = []
    if system is not None:
        openai_messages.append({"role": "system", "content": system})

    for message in messages:
        role = message["role"]
        content = message["content"]

        if isinstance(content, str):
            openai_messages.append({"role": role, "content": content})
            continue

        if role == "assistant":
            openai_messages.append(_assistant_blocks_to_openai(content))
        elif role == "user":
            openai_messages.extend(_user_blocks_to_openai(content))
        else:
            raise ValueError(
                f"Unsupported message role for OpenAI-compatible "
                f"translation: {role!r}."
            )

    return openai_messages


def _assistant_blocks_to_openai(blocks: list[dict[str, Any]]) -> dict[str, Any]:
    text_parts: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    for block in blocks:
        block_type = block.get("type")
        if block_type == "text":
            text_parts.append(block.get("text", ""))
        elif block_type == "tool_use":
            tool_calls.append(
                {
                    "id": block["id"],
                    "type": "function",
                    "function": {
                        "name": block["name"],
                        "arguments": json.dumps(block.get("input") or {}),
                    },
                }
            )
        # thinking / redacted_thinking: dropped, no OpenAI equivalent.

    message: dict[str, Any] = {
        "role": "assistant",
        "content": "\n".join(text_parts) if text_parts else None,
    }
    if tool_calls:
        message["tool_calls"] = tool_calls
    return message


def _user_blocks_to_openai(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    text_parts: list[str] = []
    for block in blocks:
        block_type = block.get("type")
        if block_type == "tool_result":
            block_content = block.get("content")
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": block.get("tool_use_id"),
                    "content": (
                        block_content
                        if isinstance(block_content, str)
                        else json.dumps(block_content)
                    ),
                }
            )
        elif block_type == "text":
            text_parts.append(block.get("text", ""))
    if text_parts:
        messages.append({"role": "user", "content": "\n".join(text_parts)})
    return messages


def anthropic_tools_to_openai(
    tools: Optional[list[dict[str, Any]]],
) -> Optional[list[dict[str, Any]]]:
    """Translate Anthropic-shaped tool schemas into OpenAI's function format.

    Args:
        tools: Anthropic-shaped tools (``name``, ``description``,
            ``input_schema``), as rendered by
            :meth:`~agentmeshai.registry.ToolRegistry.to_anthropic_tools`.

    Returns:
        OpenAI-shaped ``tools``, or ``None`` if ``tools`` is empty/``None``.
    """
    if not tools:
        return None
    return [
        {
            "type": "function",
            "function": {
                "name": tool["name"],
                "description": tool.get("description", ""),
                "parameters": tool.get(
                    "input_schema", {"type": "object", "properties": {}}
                ),
            },
        }
        for tool in tools
    ]


#: OpenAI ``finish_reason`` to this framework's canonical ``stop_reason``.
_FINISH_REASON_TO_STOP_REASON: dict[str, str] = {
    "stop": "end_turn",
    "length": "max_tokens",
    "tool_calls": "tool_use",
    "content_filter": "refusal",
}


def openai_response_to_canonical(
    data: dict[str, Any], model: str
) -> dict[str, Any]:
    """Translate an OpenAI chat-completions response into the canonical shape.

    Args:
        data: The parsed JSON response body.
        model: The model that was requested — used only if the response
            body doesn't echo one back.

    Returns:
        A dict in the same canonical shape
        :func:`normalize_anthropic_response` produces.
    """
    choice = data["choices"][0]
    message = choice.get("message", {})
    content: list[dict[str, Any]] = []

    text = message.get("content")
    if text:
        content.append({"type": "text", "text": text})

    for call in message.get("tool_calls") or []:
        function = call.get("function", {})
        try:
            arguments = json.loads(function.get("arguments") or "{}")
        except json.JSONDecodeError:
            arguments = {}
        content.append(
            {
                "type": "tool_use",
                "id": call["id"],
                "name": function.get("name", ""),
                "input": arguments,
            }
        )

    finish_reason = choice.get("finish_reason")
    stop_reason = _FINISH_REASON_TO_STOP_REASON.get(finish_reason, finish_reason)
    usage = data.get("usage") or {}

    return {
        "content": content,
        "stop_reason": stop_reason,
        "stop_details": (
            {"category": finish_reason, "explanation": None}
            if stop_reason == "refusal"
            else None
        ),
        "model": data.get("model", model),
        "usage": {
            "input_tokens": usage.get("prompt_tokens", 0),
            "output_tokens": usage.get("completion_tokens", 0),
        },
    }


class OpenAICompatibleAdapter:
    """Adapter for OpenAI and any OpenAI-wire-compatible provider.

    Real-world OpenAI and DeepSeek (among others) share this chat-
    completions wire format, differing only in base URL and model names
    — so one adapter, parameterized by ``base_url``, serves both. Uses
    the standard library for the HTTP call rather than adding a
    third-party HTTP client as a new dependency.

    Attributes:
        base_url: API base URL, e.g. ``"https://api.openai.com/v1"`` or
            ``"https://api.deepseek.com/v1"``.
    """

    def __init__(
        self,
        *,
        base_url: str,
        api_key_env: Optional[str] = None,
        http_post: HttpPost = _default_http_post,
    ) -> None:
        """Create the adapter.

        Args:
            base_url: API base URL (no trailing slash needed).
            api_key_env: Environment variable holding the API key, sent
                as an ``Authorization: Bearer`` header.
            http_post: POST implementation, injectable so tests never
                make a real network call.
        """
        self.base_url = base_url.rstrip("/")
        self._api_key_env = api_key_env
        self._http_post = http_post

    def _api_key(self) -> str:
        if not self._api_key_env:
            raise ProviderCredentialsMissingError(
                f"No api_key_env configured for the provider at "
                f"{self.base_url}."
            )
        key = os.environ.get(self._api_key_env)
        if not key:
            raise ProviderCredentialsMissingError(
                f"Environment variable {self._api_key_env!r} is not set; "
                f"cannot call {self.base_url}."
            )
        return key

    def call(
        self,
        *,
        model: str,
        max_tokens: int,
        system: Optional[str],
        messages: list[dict[str, Any]],
        tools: Optional[list[dict[str, Any]]],
        extra: dict[str, Any],
    ) -> dict[str, Any]:
        """POST one chat-completions request and normalize the response."""
        api_key = self._api_key()
        body: dict[str, Any] = {
            "model": model,
            "max_tokens": max_tokens,
            "messages": anthropic_messages_to_openai(system, messages),
        }
        openai_tools = anthropic_tools_to_openai(tools)
        if openai_tools:
            body["tools"] = openai_tools
        body.update(extra)

        headers = {"Authorization": f"Bearer {api_key}"}
        data = self._http_post(f"{self.base_url}/chat/completions", headers, body)
        return openai_response_to_canonical(data, model)


# --------------------------------------------------------------------------
# Router
# --------------------------------------------------------------------------

#: Default factory per built-in provider name. A caller can add to or
#: override this via :class:`ModelRouter`'s ``adapter_factories``. Every
#: entry but ``anthropic`` is an :class:`OpenAICompatibleAdapter` — these
#: providers are named here purely for a working default ``base_url`` and
#: :data:`DEFAULT_PROVIDER_PREFIXES` entry; naming one isn't required to
#: use it (see :class:`ModelRouter`'s fallback for any other provider name
#: that sets ``base_url``).
DEFAULT_ADAPTER_FACTORIES: dict[str, Callable[[ProviderSettings], ProviderAdapter]] = {
    "anthropic": lambda p: AnthropicAdapter(api_key_env=p.api_key_env),
    "openai": lambda p: OpenAICompatibleAdapter(
        base_url=p.base_url or "https://api.openai.com/v1",
        api_key_env=p.api_key_env,
    ),
    "deepseek": lambda p: OpenAICompatibleAdapter(
        base_url=p.base_url or "https://api.deepseek.com/v1",
        api_key_env=p.api_key_env,
    ),
    "gemini": lambda p: OpenAICompatibleAdapter(
        base_url=p.base_url or "https://generativelanguage.googleapis.com/v1beta/openai",
        api_key_env=p.api_key_env,
    ),
    "groq": lambda p: OpenAICompatibleAdapter(
        base_url=p.base_url or "https://api.groq.com/openai/v1",
        api_key_env=p.api_key_env,
    ),
}


class ModelRouter:
    """Chooses a provider/model per call and logs which one handled it.

    Attributes:
        settings: The routing policy — default model and enabled
            providers.
        metrics_path: JSONL file one line is appended to per call, in the
            same shape :class:`~agentmeshai.context_compression.ContextOptimizer`
            writes to — the two are meant to share one run-level metrics
            file, distinguished by a ``"kind"`` field.
    """

    def __init__(
        self,
        settings: RouterSettings,
        *,
        adapter_factories: Optional[
            dict[str, Callable[[ProviderSettings], ProviderAdapter]]
        ] = None,
        metrics_path: Optional[Union[str, Path]] = None,
        env: Optional[dict[str, str]] = None,
    ) -> None:
        """Create a router.

        Args:
            settings: Routing policy to enforce.
            adapter_factories: Provider name to a callable building that
                provider's adapter from its :class:`ProviderSettings`.
                Merged over :data:`DEFAULT_ADAPTER_FACTORIES` — pass a
                fake factory here to test routing without any adapter
                making a real call.
            metrics_path: JSONL file to log routing decisions to. Omit to
                skip metrics logging.
            env: Environment mapping to check opt-in flags against.
                Defaults to the real process environment; injectable for
                tests.
        """
        self.settings = settings
        self._adapter_factories = {
            **DEFAULT_ADAPTER_FACTORIES,
            **(adapter_factories or {}),
        }
        self._adapters: dict[str, ProviderAdapter] = {}
        self.metrics_path = Path(metrics_path) if metrics_path else None
        self._env = env if env is not None else os.environ

    def resolve_model(self, override: Optional[str] = None) -> str:
        """Return the model a call should use.

        Args:
            override: A run's forced model choice, or ``None`` to defer
                to :attr:`RouterSettings.default_model`.

        Returns:
            ``override`` if given, else the configured default.
        """
        return override or self.settings.default_model

    def provider_name_for(self, model: str) -> str:
        """Return the provider name a model id belongs to.

        Checks :attr:`RouterSettings.model_provider_overrides` first, then
        the built-in prefix table.
        """
        if model in self.settings.model_provider_overrides:
            return self.settings.model_provider_overrides[model]
        return provider_for_model(model)

    def call(
        self,
        *,
        model: Optional[str] = None,
        max_tokens: int,
        system: Optional[str],
        messages: list[dict[str, Any]],
        tools: Optional[list[dict[str, Any]]],
        run_id: str,
        extra: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """Resolve, gate, and issue one model call.

        Args:
            model: Forced model for this call, or ``None`` for the
                configured default.
            max_tokens: Output ceiling.
            system: System prompt.
            messages: Anthropic-shaped conversation so far.
            tools: Anthropic-shaped tool schemas, or ``None``.
            run_id: The run this call belongs to, stamped onto the
                metrics line.
            extra: Extra request params merged into the provider-specific
                request (e.g. ``thinking``), passed through as-is.

        Returns:
            The canonical response dict.

        Raises:
            UnknownModelProviderError: If the resolved model matches no
                configured or built-in provider.
            ProviderNotConfiguredError: If the resolved provider has no
                settings entry, or no adapter factory is registered for
                it.
            ProviderDisabledError: If the provider is configured but
                disabled.
            ProviderOptInRequiredError: If the provider requires opt-in
                and its flag isn't set — refused, never silently routed
                elsewhere.
            ProviderCredentialsMissingError: If the provider's API key
                environment variable isn't set.
        """
        resolved_model = self.resolve_model(model)
        provider_name = self.provider_name_for(resolved_model)
        provider = self._provider_settings(provider_name)
        self._check_opt_in(provider)
        adapter = self._adapter_for(provider)

        response = adapter.call(
            model=resolved_model,
            max_tokens=max_tokens,
            system=system,
            messages=messages,
            tools=tools,
            extra=extra or {},
        )
        self._log_metrics(run_id, resolved_model, provider_name)
        return response

    def _provider_settings(self, provider_name: str) -> ProviderSettings:
        provider = self.settings.providers.get(provider_name)
        if provider is None:
            raise ProviderNotConfiguredError(
                f"No provider settings for {provider_name!r}. Configured: "
                f"{sorted(self.settings.providers) or 'none'}."
            )
        if not provider.enabled:
            raise ProviderDisabledError(
                f"Provider {provider_name!r} is configured but not enabled."
            )
        return provider

    def _check_opt_in(self, provider: ProviderSettings) -> None:
        if not provider.requires_opt_in:
            return
        flag_value = self._env.get(provider.opt_in_env or "")
        if _is_truthy(flag_value):
            return
        reason = provider.hosting_notice or (
            f"{provider.name} requires an explicit opt-in before use "
            f"(data residency / hosting disclosure)."
        )
        raise ProviderOptInRequiredError(
            f"Refusing to route to {provider.name!r}: {reason} Set "
            f"{provider.opt_in_env}=1 to opt in."
        )

    def _adapter_for(self, provider: ProviderSettings) -> ProviderAdapter:
        if provider.name not in self._adapters:
            factory = self._adapter_factories.get(provider.name)
            if factory is None:
                factory = self._generic_openai_compatible_factory(provider)
            self._adapters[provider.name] = factory(provider)
        return self._adapters[provider.name]

    def _generic_openai_compatible_factory(
        self, provider: ProviderSettings
    ) -> Callable[[ProviderSettings], ProviderAdapter]:
        """Fallback for a provider name with no registered adapter factory.

        Any provider is presumed to speak the OpenAI chat-completions wire
        format if its settings give a ``base_url`` to send that wire
        format to — the same assumption ``openai``/``deepseek``/``gemini``/
        ``groq``'s own default factories make, just for a provider this
        router wasn't told about by name in advance. Together AI,
        Fireworks, DeepInfra, a self-hosted vLLM/Ollama endpoint, or any
        future OpenAI-compatible host all work this way, from settings
        alone. Only a provider with no ``base_url`` at all is a genuine
        "never heard of it" case — raised, not guessed at, since there's
        nothing here to build any adapter from.
        """
        if provider.base_url is None:
            raise ProviderNotConfiguredError(
                f"No adapter registered for provider {provider.name!r}, and "
                f"no base_url set to fall back to a generic OpenAI-"
                f"compatible adapter. Either set base_url in this "
                f"provider's settings (for any OpenAI-wire-compatible "
                f"host), or pass a ModelRouter(adapter_factories={{...}}) "
                f"entry for a provider with a different wire format."
            )
        return lambda p: OpenAICompatibleAdapter(
            base_url=p.base_url, api_key_env=p.api_key_env
        )

    def _log_metrics(self, run_id: str, model: str, provider_name: str) -> None:
        """Append one JSON line recording which model/provider handled a call."""
        if self.metrics_path is None:
            return
        record = {
            "kind": "model_call",
            "timestamp": time.time(),
            "run_id": run_id,
            "model": model,
            "provider": provider_name,
        }
        self.metrics_path.parent.mkdir(parents=True, exist_ok=True)
        with self.metrics_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")

    def __repr__(self) -> str:
        return (
            f"ModelRouter(default_model={self.settings.default_model!r}, "
            f"providers={sorted(self.settings.providers)})"
        )
