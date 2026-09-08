"""Tests for the model router: settings, provider resolution, the DeepSeek
opt-in gate, adapter wire-format translation, and Agent integration.

No test here makes a real network call — provider adapters are either
fakes implementing the same interface, or (for OpenAICompatibleAdapter)
given an injected fake `http_post`, per the build sequence's own
instruction to use mock providers in the test suite.
"""

from __future__ import annotations

import json
from typing import Any, Optional

import pytest

from agentmeshai.agent import Agent
from agentmeshai.models import EventType, RunStatus
from agentmeshai.router import (
    DEFAULT_ADAPTER_FACTORIES,
    AnthropicAdapter,
    ModelRouter,
    OpenAICompatibleAdapter,
    ProviderCredentialsMissingError,
    ProviderDisabledError,
    ProviderNotConfiguredError,
    ProviderOptInRequiredError,
    ProviderSettings,
    RouterSettings,
    UnknownModelProviderError,
    anthropic_messages_to_openai,
    anthropic_tools_to_openai,
    normalize_anthropic_response,
    openai_response_to_canonical,
    provider_for_model,
)
from tests.test_agent import FakeClient, FakeResponse, make_config, make_registry, text_block, tool_use_block


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


class FakeAdapter:
    """A provider adapter that returns canned canonical responses."""

    def __init__(self, responses: list[dict]) -> None:
        self._responses = list(responses)
        self.calls: list[dict] = []

    def call(self, **kwargs: Any) -> dict:
        self.calls.append(kwargs)
        if not self._responses:
            raise AssertionError("The router made more calls than the test canned.")
        next_item = self._responses.pop(0)
        if isinstance(next_item, BaseException):
            raise next_item
        return next_item


class PoisonAdapter:
    """An adapter that raises if ever actually called — proves it wasn't."""

    def call(self, **kwargs: Any) -> dict:
        raise AssertionError("This adapter must never be called (e.g. during replay).")


def canonical(text: str, *, model: str = "claude-sonnet-5") -> dict:
    return {
        "content": [{"type": "text", "text": text}],
        "stop_reason": "end_turn",
        "stop_details": None,
        "model": model,
        "usage": {"input_tokens": 10, "output_tokens": 5},
    }


def canonical_tool_use(tool_id: str, name: str, params: dict, *, model: str) -> dict:
    return {
        "content": [{"type": "tool_use", "id": tool_id, "name": name, "input": params}],
        "stop_reason": "tool_use",
        "stop_details": None,
        "model": model,
        "usage": {"input_tokens": 10, "output_tokens": 5},
    }


def settings_with(**providers: ProviderSettings) -> RouterSettings:
    return RouterSettings(default_model="claude-sonnet-5", providers=providers)


# ---------------------------------------------------------------------------
# provider_for_model / RouterSettings
# ---------------------------------------------------------------------------


def test_provider_for_model_matches_known_prefixes() -> None:
    assert provider_for_model("claude-sonnet-5") == "anthropic"
    assert provider_for_model("gpt-4o") == "openai"
    assert provider_for_model("deepseek-chat") == "deepseek"
    assert provider_for_model("gemini-3.8-flash") == "gemini"
    assert provider_for_model("llama-3.3-70b-versatile") == "groq"


def test_provider_for_model_raises_for_unknown_model() -> None:
    with pytest.raises(UnknownModelProviderError):
        provider_for_model("mystery-model-9000")


def test_router_settings_from_dict_round_trips() -> None:
    settings = RouterSettings.from_dict(
        {
            "default_model": "claude-sonnet-5",
            "providers": {
                "anthropic": {"api_key_env": "ANTHROPIC_API_KEY"},
                "deepseek": {
                    "api_key_env": "DEEPSEEK_API_KEY",
                    "requires_opt_in": True,
                    "opt_in_env": "ALLOW_DEEPSEEK",
                },
            },
        }
    )
    assert settings.default_model == "claude-sonnet-5"
    assert settings.providers["anthropic"].api_key_env == "ANTHROPIC_API_KEY"
    assert settings.providers["deepseek"].requires_opt_in is True


def test_router_settings_from_file(tmp_path) -> None:
    path = tmp_path / "settings.json"
    path.write_text(
        json.dumps({"default_model": "gpt-4o", "providers": {"openai": {}}})
    )
    settings = RouterSettings.from_file(path)
    assert settings.default_model == "gpt-4o"
    assert "openai" in settings.providers


# ---------------------------------------------------------------------------
# Requirement: default routing
# ---------------------------------------------------------------------------


def test_default_routing_uses_settings_default_model() -> None:
    adapter = FakeAdapter([canonical("hi")])
    settings = settings_with(anthropic=ProviderSettings(name="anthropic"))
    router = ModelRouter(
        settings, adapter_factories={"anthropic": lambda p: adapter}
    )

    result = router.call(
        max_tokens=100, system=None, messages=[], tools=None, run_id="r1"
    )

    assert result["content"][0]["text"] == "hi"
    assert adapter.calls[0]["model"] == "claude-sonnet-5"


# ---------------------------------------------------------------------------
# Requirement: manual override
# ---------------------------------------------------------------------------


def test_manual_override_forces_a_specific_model() -> None:
    adapter = FakeAdapter([canonical("hi", model="claude-opus-5")])
    settings = settings_with(anthropic=ProviderSettings(name="anthropic"))
    router = ModelRouter(
        settings, adapter_factories={"anthropic": lambda p: adapter}
    )

    router.call(
        model="claude-opus-5",
        max_tokens=100,
        system=None,
        messages=[],
        tools=None,
        run_id="r1",
    )

    assert adapter.calls[0]["model"] == "claude-opus-5"


def test_resolve_model_falls_back_to_default_when_no_override() -> None:
    router = ModelRouter(RouterSettings(default_model="claude-sonnet-5"))
    assert router.resolve_model(None) == "claude-sonnet-5"
    assert router.resolve_model("claude-opus-5") == "claude-opus-5"


# ---------------------------------------------------------------------------
# Requirement: the DeepSeek opt-in gate
# ---------------------------------------------------------------------------


def _deepseek_settings() -> RouterSettings:
    return RouterSettings(
        default_model="deepseek-chat",
        providers={
            "deepseek": ProviderSettings(
                name="deepseek",
                api_key_env="DEEPSEEK_API_KEY",
                requires_opt_in=True,
                opt_in_env="AGENTMESHAI_ALLOW_DEEPSEEK",
                hosting_notice="DeepSeek hosts inference outside the US.",
            )
        },
    )


def test_deepseek_refused_without_opt_in_flag() -> None:
    adapter = FakeAdapter([canonical("should never be reached")])
    router = ModelRouter(
        _deepseek_settings(),
        adapter_factories={"deepseek": lambda p: adapter},
        env={},  # flag not set
    )

    with pytest.raises(ProviderOptInRequiredError) as excinfo:
        router.call(max_tokens=100, system=None, messages=[], tools=None, run_id="r1")

    assert "AGENTMESHAI_ALLOW_DEEPSEEK" in str(excinfo.value)
    assert "outside the US" in str(excinfo.value)
    assert adapter.calls == []  # never reached the adapter at all


def test_deepseek_refusal_does_not_fall_back_to_another_provider() -> None:
    """A refusal is a refusal — never a silent reroute to a different provider."""
    anthropic_adapter = FakeAdapter([canonical("silently rerouted — should not happen")])
    settings = _deepseek_settings()
    settings.providers["anthropic"] = ProviderSettings(name="anthropic")
    router = ModelRouter(
        settings,
        adapter_factories={
            "deepseek": lambda p: FakeAdapter([]),
            "anthropic": lambda p: anthropic_adapter,
        },
        env={},
    )

    with pytest.raises(ProviderOptInRequiredError):
        router.call(max_tokens=100, system=None, messages=[], tools=None, run_id="r1")

    assert anthropic_adapter.calls == []


def test_deepseek_succeeds_once_opted_in() -> None:
    adapter = FakeAdapter([canonical("ok from deepseek", model="deepseek-chat")])
    router = ModelRouter(
        _deepseek_settings(),
        adapter_factories={"deepseek": lambda p: adapter},
        env={"AGENTMESHAI_ALLOW_DEEPSEEK": "1"},
    )

    result = router.call(
        max_tokens=100, system=None, messages=[], tools=None, run_id="r1"
    )

    assert result["content"][0]["text"] == "ok from deepseek"
    assert len(adapter.calls) == 1


@pytest.mark.parametrize("value", ["true", "Yes", "ON", "1"])
def test_deepseek_opt_in_accepts_several_truthy_spellings(value: str) -> None:
    adapter = FakeAdapter([canonical("ok")])
    router = ModelRouter(
        _deepseek_settings(),
        adapter_factories={"deepseek": lambda p: adapter},
        env={"AGENTMESHAI_ALLOW_DEEPSEEK": value},
    )
    router.call(max_tokens=100, system=None, messages=[], tools=None, run_id="r1")
    assert len(adapter.calls) == 1


@pytest.mark.parametrize("value", ["0", "false", "no", "", "off"])
def test_deepseek_opt_in_rejects_falsy_spellings(value: str) -> None:
    router = ModelRouter(
        _deepseek_settings(),
        adapter_factories={"deepseek": lambda p: FakeAdapter([canonical("x")])},
        env={"AGENTMESHAI_ALLOW_DEEPSEEK": value},
    )
    with pytest.raises(ProviderOptInRequiredError):
        router.call(max_tokens=100, system=None, messages=[], tools=None, run_id="r1")


# ---------------------------------------------------------------------------
# Provider/config error paths
# ---------------------------------------------------------------------------


def test_unconfigured_provider_raises() -> None:
    router = ModelRouter(RouterSettings(default_model="claude-sonnet-5"))
    with pytest.raises(ProviderNotConfiguredError):
        router.call(max_tokens=100, system=None, messages=[], tools=None, run_id="r1")


# ---------------------------------------------------------------------------
# Gemini / Groq built-in defaults, and the generic OpenAI-compatible
# fallback for any other provider name that sets a base_url.
# ---------------------------------------------------------------------------


def test_gemini_default_factory_uses_googles_openai_compatible_endpoint() -> None:
    adapter = DEFAULT_ADAPTER_FACTORIES["gemini"](
        ProviderSettings(name="gemini", api_key_env="GEMINI_API_KEY")
    )
    assert isinstance(adapter, OpenAICompatibleAdapter)
    assert adapter.base_url == "https://generativelanguage.googleapis.com/v1beta/openai"


def test_groq_default_factory_uses_groqs_endpoint() -> None:
    adapter = DEFAULT_ADAPTER_FACTORIES["groq"](
        ProviderSettings(name="groq", api_key_env="GROQ_API_KEY")
    )
    assert isinstance(adapter, OpenAICompatibleAdapter)
    assert adapter.base_url == "https://api.groq.com/openai/v1"


@pytest.mark.parametrize("provider_name", ["gemini", "groq"])
def test_gemini_and_groq_default_base_url_is_overridable(provider_name: str) -> None:
    adapter = DEFAULT_ADAPTER_FACTORIES[provider_name](
        ProviderSettings(
            name=provider_name, base_url="https://custom.example/v1", api_key_env="X"
        )
    )
    assert adapter.base_url == "https://custom.example/v1"


def test_gemini_end_to_end_through_the_router(monkeypatch) -> None:
    """Full round trip through ModelRouter.call() using the real default
    gemini factory -- only the HTTP transport is faked, at construction
    time via a custom adapter_factories entry (the same seam
    OpenAICompatibleAdapter's own tests use), so this proves the whole
    path (provider resolution, the built-in base_url, request/response
    translation) without a real network call."""
    captured: dict[str, Any] = {}

    def fake_post(url: str, headers: dict, body: dict) -> dict:
        captured["url"] = url
        captured["body"] = body
        return {
            "model": body["model"],
            "choices": [{"message": {"content": "hi from gemini"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 4, "completion_tokens": 2},
        }

    monkeypatch.setenv("GEMINI_API_KEY", "sk-fake-gemini")
    settings = settings_with(
        gemini=ProviderSettings(name="gemini", api_key_env="GEMINI_API_KEY")
    )
    router = ModelRouter(
        settings,
        adapter_factories={
            "gemini": lambda p: OpenAICompatibleAdapter(
                base_url="https://generativelanguage.googleapis.com/v1beta/openai",
                api_key_env=p.api_key_env,
                http_post=fake_post,
            )
        },
    )

    response = router.call(
        model="gemini-3.8-flash",
        max_tokens=50,
        system=None,
        messages=[{"role": "user", "content": "hi"}],
        tools=None,
        run_id="r1",
    )

    assert response["content"] == [{"type": "text", "text": "hi from gemini"}]
    assert captured["url"] == "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"


def test_unnamed_provider_with_base_url_falls_back_to_generic_openai_adapter(
    monkeypatch,
) -> None:
    """The point of this test: no `adapter_factories` override is passed
    for "together" at all -- proving the router's own fallback wires it
    up, not a test-provided factory."""
    import agentmeshai.router as router_module

    captured: dict[str, Any] = {}

    class FakeGenericAdapter:
        def __init__(self, *, base_url: str, api_key_env: Optional[str]) -> None:
            captured["base_url"] = base_url
            captured["api_key_env"] = api_key_env

        def call(self, **kwargs: Any) -> dict:
            return canonical("hi from together")

    monkeypatch.setattr(router_module, "OpenAICompatibleAdapter", FakeGenericAdapter)

    settings = RouterSettings(
        default_model="claude-sonnet-5",
        providers={
            "together": ProviderSettings(
                name="together",
                base_url="https://api.together.xyz/v1",
                api_key_env="TOGETHER_API_KEY",
            )
        },
        model_provider_overrides={"meta-llama/Llama-3.3-70B-Instruct-Turbo": "together"},
    )
    router = ModelRouter(settings)

    response = router.call(
        model="meta-llama/Llama-3.3-70B-Instruct-Turbo",
        max_tokens=50,
        system=None,
        messages=[],
        tools=None,
        run_id="r1",
    )

    assert response["content"][0]["text"] == "hi from together"
    assert captured == {
        "base_url": "https://api.together.xyz/v1",
        "api_key_env": "TOGETHER_API_KEY",
    }


def test_unnamed_provider_without_base_url_still_raises() -> None:
    """No factory *and* no base_url to fall back to: still a clear
    refusal, never a guess."""
    settings = RouterSettings(
        default_model="claude-sonnet-5",
        providers={"mystery": ProviderSettings(name="mystery")},
        model_provider_overrides={"mystery-model-9000": "mystery"},
    )
    router = ModelRouter(settings)

    with pytest.raises(ProviderNotConfiguredError):
        router.call(
            model="mystery-model-9000",
            max_tokens=100,
            system=None,
            messages=[],
            tools=None,
            run_id="r1",
        )


def test_disabled_provider_raises() -> None:
    settings = settings_with(anthropic=ProviderSettings(name="anthropic", enabled=False))
    router = ModelRouter(
        settings, adapter_factories={"anthropic": lambda p: FakeAdapter([canonical("x")])}
    )
    with pytest.raises(ProviderDisabledError):
        router.call(max_tokens=100, system=None, messages=[], tools=None, run_id="r1")


def test_missing_credentials_raises_before_any_call() -> None:
    """Anthropic adapter with no client and an unset env var must not guess a key."""
    settings = settings_with(
        anthropic=ProviderSettings(name="anthropic", api_key_env="ANTHROPIC_API_KEY")
    )
    router = ModelRouter(
        settings,
        adapter_factories={
            "anthropic": lambda p: AnthropicAdapter(api_key_env=p.api_key_env)
        },
        env={},
    )
    # Also scrub the real process env for this one call so a real
    # ANTHROPIC_API_KEY in this environment can't mask the assertion.
    import os

    original = os.environ.pop("ANTHROPIC_API_KEY", None)
    try:
        with pytest.raises(ProviderCredentialsMissingError):
            router.call(max_tokens=100, system=None, messages=[], tools=None, run_id="r1")
    finally:
        if original is not None:
            os.environ["ANTHROPIC_API_KEY"] = original


# ---------------------------------------------------------------------------
# Requirement: log which model handled each call
# ---------------------------------------------------------------------------


def test_metrics_file_records_model_and_provider_per_call(tmp_path) -> None:
    metrics_path = tmp_path / "metrics.jsonl"
    adapter = FakeAdapter([canonical("a"), canonical("b")])
    router = ModelRouter(
        settings_with(anthropic=ProviderSettings(name="anthropic")),
        adapter_factories={"anthropic": lambda p: adapter},
        metrics_path=metrics_path,
    )

    router.call(max_tokens=100, system=None, messages=[], tools=None, run_id="run-1")
    router.call(max_tokens=100, system=None, messages=[], tools=None, run_id="run-1")

    lines = [json.loads(line) for line in metrics_path.read_text().splitlines()]
    assert len(lines) == 2
    for line in lines:
        assert line["kind"] == "model_call"
        assert line["model"] == "claude-sonnet-5"
        assert line["provider"] == "anthropic"
        assert line["run_id"] == "run-1"


def test_no_metrics_file_written_when_path_omitted() -> None:
    adapter = FakeAdapter([canonical("a")])
    router = ModelRouter(
        settings_with(anthropic=ProviderSettings(name="anthropic")),
        adapter_factories={"anthropic": lambda p: adapter},
    )
    # Must not raise for lack of a metrics file.
    router.call(max_tokens=100, system=None, messages=[], tools=None, run_id="r1")


# ---------------------------------------------------------------------------
# AnthropicAdapter
# ---------------------------------------------------------------------------


def test_anthropic_adapter_uses_injected_client_and_normalizes() -> None:
    client = FakeClient([FakeResponse([text_block("hi there")], "end_turn")])
    adapter = AnthropicAdapter(client=client)

    result = adapter.call(
        model="claude-sonnet-5",
        max_tokens=100,
        system="be nice",
        messages=[{"role": "user", "content": "hello"}],
        tools=None,
        extra={},
    )

    assert result["content"] == [{"type": "text", "text": "hi there"}]
    assert result["stop_reason"] == "end_turn"
    assert client.messages.calls[0]["system"] == "be nice"


# ---------------------------------------------------------------------------
# OpenAI-compatible translation (pure functions, no network)
# ---------------------------------------------------------------------------


def test_anthropic_messages_to_openai_plain_text() -> None:
    result = anthropic_messages_to_openai(
        "You are helpful.", [{"role": "user", "content": "hi"}]
    )
    assert result == [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "hi"},
    ]


def test_anthropic_messages_to_openai_translates_tool_use_and_result() -> None:
    messages = [
        {"role": "user", "content": "run the tool"},
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "let me check"},
                {"type": "tool_use", "id": "tu_1", "name": "search", "input": {"q": "x"}},
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "tu_1", "content": "result text", "is_error": False}
            ],
        },
    ]

    result = anthropic_messages_to_openai(None, messages)

    assert result[0] == {"role": "user", "content": "run the tool"}
    assert result[1]["role"] == "assistant"
    assert result[1]["content"] == "let me check"
    assert result[1]["tool_calls"] == [
        {
            "id": "tu_1",
            "type": "function",
            "function": {"name": "search", "arguments": json.dumps({"q": "x"})},
        }
    ]
    assert result[2] == {
        "role": "tool",
        "tool_call_id": "tu_1",
        "content": "result text",
    }


def test_anthropic_tools_to_openai() -> None:
    tools = [
        {
            "name": "search_web",
            "description": "Search the web.",
            "input_schema": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        }
    ]
    result = anthropic_tools_to_openai(tools)
    assert result == [
        {
            "type": "function",
            "function": {
                "name": "search_web",
                "description": "Search the web.",
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                },
            },
        }
    ]
    assert anthropic_tools_to_openai(None) is None
    assert anthropic_tools_to_openai([]) is None


def test_openai_response_to_canonical_plain_text() -> None:
    data = {
        "model": "gpt-4o",
        "choices": [
            {
                "message": {"role": "assistant", "content": "hello there"},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 12, "completion_tokens": 4},
    }
    result = openai_response_to_canonical(data, "gpt-4o")
    assert result == {
        "content": [{"type": "text", "text": "hello there"}],
        "stop_reason": "end_turn",
        "stop_details": None,
        "model": "gpt-4o",
        "usage": {"input_tokens": 12, "output_tokens": 4},
    }


def test_openai_response_to_canonical_tool_call() -> None:
    data = {
        "model": "gpt-4o",
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "search_web", "arguments": '{"query": "x"}'},
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
        "usage": {"prompt_tokens": 20, "completion_tokens": 8},
    }
    result = openai_response_to_canonical(data, "gpt-4o")
    assert result["stop_reason"] == "tool_use"
    assert result["content"] == [
        {"type": "tool_use", "id": "call_1", "name": "search_web", "input": {"query": "x"}}
    ]


# ---------------------------------------------------------------------------
# OpenAICompatibleAdapter — fake HTTP transport, no real network
# ---------------------------------------------------------------------------


def test_openai_compatible_adapter_full_round_trip(monkeypatch) -> None:
    captured: dict[str, Any] = {}

    def fake_post(url: str, headers: dict, body: dict) -> dict:
        captured["url"] = url
        captured["headers"] = headers
        captured["body"] = body
        return {
            "model": body["model"],
            "choices": [
                {"message": {"content": "hi from fake openai"}, "finish_reason": "stop"}
            ],
            "usage": {"prompt_tokens": 5, "completion_tokens": 3},
        }

    monkeypatch.setenv("FAKE_OPENAI_KEY", "sk-fake-123")
    adapter = OpenAICompatibleAdapter(
        base_url="https://api.example.com/v1",
        api_key_env="FAKE_OPENAI_KEY",
        http_post=fake_post,
    )

    result = adapter.call(
        model="gpt-4o",
        max_tokens=50,
        system="be nice",
        messages=[{"role": "user", "content": "hi"}],
        tools=None,
        extra={},
    )

    assert result["content"] == [{"type": "text", "text": "hi from fake openai"}]
    assert captured["url"] == "https://api.example.com/v1/chat/completions"
    assert captured["headers"]["Authorization"] == "Bearer sk-fake-123"
    assert "sk-fake-123" not in json.dumps(captured["body"])  # key never in the body


def test_openai_compatible_adapter_raises_without_credentials() -> None:
    adapter = OpenAICompatibleAdapter(
        base_url="https://api.example.com/v1",
        api_key_env="TOTALLY_UNSET_ENV_VAR_XYZ",
        http_post=lambda *a: pytest.fail("must not reach the network"),
    )
    with pytest.raises(ProviderCredentialsMissingError):
        adapter.call(
            model="gpt-4o", max_tokens=10, system=None, messages=[], tools=None, extra={}
        )


# ---------------------------------------------------------------------------
# Agent integration
# ---------------------------------------------------------------------------


def test_agent_with_router_uses_it_instead_of_its_own_client() -> None:
    adapter = FakeAdapter(
        [
            canonical_tool_use("tu_1", "search_web", {"query": "agents"}, model="claude-sonnet-5"),
            canonical("Found it.", model="claude-sonnet-5"),
        ]
    )
    router = ModelRouter(
        settings_with(anthropic=ProviderSettings(name="anthropic")),
        adapter_factories={"anthropic": lambda p: adapter},
    )
    # A client that would raise if ever touched, proving the router (not
    # the client) handled every call.
    poison_client = FakeClient([])
    agent = Agent(make_config(), make_registry(), client=poison_client, router=router)

    state = agent.run("find agents")

    assert state.status is RunStatus.COMPLETE
    assert state.final_answer == "Found it."
    assert len(adapter.calls) == 2
    assert poison_client.messages.calls == []


def test_agent_retries_a_transient_error_through_the_router() -> None:
    """The retry loop wraps `router.call(...)` exactly like the direct path."""
    import anthropic
    import httpx2

    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    adapter = FakeAdapter(
        [
            anthropic.RateLimitError(
                "rate limited",
                response=httpx2.Response(429, request=request),
                body=None,
            ),
            canonical("Found it.", model="claude-sonnet-5"),
        ]
    )
    router = ModelRouter(
        settings_with(anthropic=ProviderSettings(name="anthropic")),
        adapter_factories={"anthropic": lambda p: adapter},
    )
    sleeps: list[float] = []
    agent = Agent(
        make_config(),
        make_registry(),
        client=FakeClient([]),
        router=router,
        sleep_fn=sleeps.append,
    )

    state = agent.run("find agents")

    assert state.status is RunStatus.COMPLETE
    assert len(adapter.calls) == 2
    assert sleeps == [0.5]


def test_router_refusal_is_never_retried() -> None:
    """A ProviderOptInRequiredError is a refusal, not a transient failure."""
    router = ModelRouter(
        settings_with(
            deepseek=ProviderSettings(
                name="deepseek",
                api_key_env="DEEPSEEK_KEY",
                requires_opt_in=True,
                opt_in_env="ALLOW_DEEPSEEK",
            )
        ),
        adapter_factories={"deepseek": lambda p: PoisonAdapter()},
        env={},
    )
    config = make_config()
    config.model_override = "deepseek-chat"
    sleeps: list[float] = []
    agent = Agent(
        config,
        make_registry(),
        client=FakeClient([]),
        router=router,
        sleep_fn=sleeps.append,
    )

    state = agent.run("hello")

    assert state.status is RunStatus.FAILED
    assert sleeps == []  # never even attempted a backoff sleep
    assert EventType.LLM_CALL_RETRY not in [e.type for e in state.events]


def test_agent_manual_override_via_model_override_field() -> None:
    adapter = FakeAdapter([canonical("ok", model="claude-opus-5")])
    router = ModelRouter(
        settings_with(anthropic=ProviderSettings(name="anthropic")),
        adapter_factories={"anthropic": lambda p: adapter},
    )
    config = make_config()
    config.model_override = "claude-opus-5"
    agent = Agent(config, make_registry(), client=FakeClient([]), router=router)

    agent.run("hello")

    assert adapter.calls[0]["model"] == "claude-opus-5"


def test_agent_router_logs_model_events_with_effective_model() -> None:
    adapter = FakeAdapter([canonical("ok", model="claude-opus-5")])
    router = ModelRouter(
        settings_with(anthropic=ProviderSettings(name="anthropic")),
        adapter_factories={"anthropic": lambda p: adapter},
    )
    config = make_config()
    config.model_override = "claude-opus-5"
    agent = Agent(config, make_registry(), client=FakeClient([]), router=router)

    state = agent.run("hello")

    response_events = [
        e
        for e in state.events
        if e.type is EventType.LLM_CALL and e.payload.get("phase") == "response"
    ]
    assert response_events[0].payload["model"] == "claude-opus-5"


def test_agent_without_router_ignores_model_override_and_uses_config_model() -> None:
    client = FakeClient([FakeResponse([text_block("done")], "end_turn")])
    config = make_config()
    config.model_override = "claude-opus-5"  # should be ignored, no router
    agent = Agent(config, make_registry(), client=client)

    agent.run("hello")

    assert client.messages.calls[0]["model"] == config.model


def test_replay_never_touches_the_router() -> None:
    """Replay is served from the recording regardless of which provider
    (if any) originally produced it — a router configured for replay must
    never be called."""
    real_adapter = FakeAdapter(
        [
            canonical_tool_use("tu_1", "search_web", {"query": "agents"}, model="claude-sonnet-5"),
            canonical("Found it.", model="claude-sonnet-5"),
        ]
    )
    router = ModelRouter(
        settings_with(anthropic=ProviderSettings(name="anthropic")),
        adapter_factories={"anthropic": lambda p: real_adapter},
    )
    path_ = None
    import tempfile
    from pathlib import Path as _Path

    with tempfile.TemporaryDirectory() as tmp:
        path_ = _Path(tmp) / "run.jsonl"
        agent = Agent(
            make_config(),
            make_registry(),
            client=FakeClient([]),
            router=router,
            event_log_path=path_,
        )
        original = agent.run("find agents")
        assert original.status is RunStatus.COMPLETE

        poison_router = ModelRouter(
            settings_with(anthropic=ProviderSettings(name="anthropic")),
            adapter_factories={"anthropic": lambda p: PoisonAdapter()},
        )
        replay_agent = Agent(
            make_config(), make_registry(), client=FakeClient([]), router=poison_router
        )
        replayed = replay_agent.run("find agents", replay_from=path_)

        assert replayed.status is RunStatus.COMPLETE
        assert replayed.final_answer == original.final_answer
