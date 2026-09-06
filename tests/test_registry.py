"""Tests for the tool registry, result cache, and safe executor."""

import pytest

from agentmeshai.models import ToolSchema
from agentmeshai.registry import (
    APPROVAL_REQUIRED,
    DuplicateToolError,
    SafeToolExecutor,
    ToolCache,
    ToolNotFoundError,
    ToolRegistry,
    requires_approval,
)


class FakeClock:
    """A hand-cranked clock, so TTL tests never sleep."""

    def __init__(self, now: float = 0.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def search_schema(name: str = "search_web") -> ToolSchema:
    """A representative tool schema."""
    return ToolSchema(
        name=name,
        description="Search the web for a query.",
        params={
            "query": {"type": "string", "description": "The search query."},
            "limit": {"type": "integer", "description": "Max results."},
        },
        required=["query"],
    )


def search_web(query: str, limit: int = 10) -> dict:
    """A representative tool implementation."""
    return {"query": query, "hits": [], "limit": limit}


# ---------------------------------------------------------------------------
# Registration and retrieval
# ---------------------------------------------------------------------------


def test_register_and_retrieve_a_tool() -> None:
    registry = ToolRegistry()
    schema = search_schema()
    registry.register(schema, search_web)

    assert registry.get("search_web") is search_web
    assert registry.get_schema("search_web") is schema
    assert "search_web" in registry
    assert len(registry) == 1


def test_all_schemas_preserves_registration_order() -> None:
    registry = ToolRegistry()
    for name in ("alpha", "beta", "gamma"):
        registry.register(search_schema(name), search_web)

    assert [schema.name for schema in registry.all_schemas()] == [
        "alpha",
        "beta",
        "gamma",
    ]
    assert registry.names() == ["alpha", "beta", "gamma"]


def test_get_raises_for_an_unregistered_tool() -> None:
    registry = ToolRegistry()
    registry.register(search_schema(), search_web)

    with pytest.raises(ToolNotFoundError) as excinfo:
        registry.get("nonexistent")

    assert "nonexistent" in str(excinfo.value)
    assert "search_web" in str(excinfo.value)


def test_get_schema_raises_for_an_unregistered_tool() -> None:
    with pytest.raises(ToolNotFoundError):
        ToolRegistry().get_schema("nonexistent")


def test_registering_a_duplicate_name_raises() -> None:
    registry = ToolRegistry()
    registry.register(search_schema(), search_web)

    with pytest.raises(DuplicateToolError):
        registry.register(search_schema(), search_web)


def test_registering_a_duplicate_name_with_replace_overwrites() -> None:
    registry = ToolRegistry()
    registry.register(search_schema(), search_web)

    def replacement(query: str, limit: int = 10) -> str:
        return "replaced"

    registry.register(search_schema(), replacement, replace=True)

    assert registry.get("search_web") is replacement
    assert len(registry) == 1


def test_registering_a_non_callable_raises() -> None:
    with pytest.raises(TypeError):
        ToolRegistry().register(search_schema(), "not a function")


def test_registering_a_required_param_that_is_not_declared_raises() -> None:
    schema = ToolSchema(
        name="broken",
        description="Requires a param it never declares.",
        params={"query": {"type": "string"}},
        required=["query", "missing"],
    )

    with pytest.raises(ValueError, match="missing"):
        ToolRegistry().register(schema, search_web)


def test_empty_registry() -> None:
    registry = ToolRegistry()

    assert len(registry) == 0
    assert registry.all_schemas() == []
    assert registry.to_anthropic_tools() == []


# ---------------------------------------------------------------------------
# Anthropic tool rendering
# ---------------------------------------------------------------------------


def test_to_anthropic_tools_produces_the_expected_shape() -> None:
    registry = ToolRegistry()
    registry.register(search_schema(), search_web)

    assert registry.to_anthropic_tools() == [
        {
            "name": "search_web",
            "description": "Search the web for a query.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "The search query."},
                    "limit": {"type": "integer", "description": "Max results."},
                },
                "required": ["query"],
            },
        }
    ]


def test_to_anthropic_tools_renders_every_registered_tool() -> None:
    registry = ToolRegistry()
    registry.register(search_schema("alpha"), search_web)
    registry.register(search_schema("beta"), search_web)

    rendered = registry.to_anthropic_tools()

    assert [tool["name"] for tool in rendered] == ["alpha", "beta"]
    for tool in rendered:
        # The three keys the Messages API expects, and nothing else.
        assert set(tool) == {"name", "description", "input_schema"}
        assert tool["input_schema"]["type"] == "object"
        assert isinstance(tool["input_schema"]["properties"], dict)
        assert isinstance(tool["input_schema"]["required"], list)


def test_to_anthropic_tools_handles_a_tool_with_no_params() -> None:
    schema = ToolSchema(
        name="now", description="Return the current time.", params={}, required=[]
    )
    registry = ToolRegistry()
    registry.register(schema, lambda: "12:00")

    assert registry.to_anthropic_tools() == [
        {
            "name": "now",
            "description": "Return the current time.",
            "input_schema": {"type": "object", "properties": {}, "required": []},
        }
    ]


def test_to_anthropic_tools_returns_copies_that_cannot_corrupt_the_registry() -> None:
    registry = ToolRegistry()
    registry.register(search_schema(), search_web)

    rendered = registry.to_anthropic_tools()
    rendered[0]["input_schema"]["properties"]["injected"] = {"type": "string"}
    rendered[0]["input_schema"]["required"].append("injected")
    # Mutating a nested parameter schema must not reach back either.
    rendered[0]["input_schema"]["properties"]["query"]["type"] = "corrupted"

    schema = registry.get_schema("search_web")
    assert "injected" not in schema.params
    assert "injected" not in schema.required
    assert schema.params["query"]["type"] == "string"

    fresh = registry.to_anthropic_tools()[0]["input_schema"]
    assert "injected" not in fresh["properties"]
    assert fresh["properties"]["query"]["type"] == "string"


# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------


def test_cache_miss_returns_none() -> None:
    cache = ToolCache()

    assert cache.get("search_web", {"query": "x"}) is None
    assert cache.misses == 1
    assert cache.hits == 0


def test_cache_hit_returns_the_cached_value() -> None:
    cache = ToolCache()
    cache.set("search_web", {"query": "x"}, {"hits": [1, 2]})

    assert cache.get("search_web", {"query": "x"}) == {"hits": [1, 2]}
    assert cache.hits == 1
    assert cache.misses == 0


def test_cache_key_ignores_param_ordering() -> None:
    cache = ToolCache()
    cache.set("search_web", {"query": "x", "limit": 5}, "cached")

    assert cache.get("search_web", {"limit": 5, "query": "x"}) == "cached"


def test_cache_distinguishes_different_params() -> None:
    cache = ToolCache()
    cache.set("search_web", {"query": "x"}, "for x")

    assert cache.get("search_web", {"query": "y"}) is None


def test_cache_distinguishes_different_tools() -> None:
    cache = ToolCache()
    cache.set("search_web", {"query": "x"}, "from search")

    assert cache.get("fetch_page", {"query": "x"}) is None


def test_cache_key_cannot_collide_across_name_boundaries() -> None:
    # "ab" + {} must not hash the same as "a" + {} — the separator matters.
    assert ToolCache.make_key("ab", {}) != ToolCache.make_key("a", {"b": None})


def test_cache_entry_expires_after_its_ttl() -> None:
    clock = FakeClock()
    cache = ToolCache(time_fn=clock)
    cache.set("search_web", {"query": "x"}, "cached", ttl_seconds=60)

    clock.advance(59)
    assert cache.get("search_web", {"query": "x"}) == "cached"

    clock.advance(1)  # exactly at the deadline
    assert cache.get("search_web", {"query": "x"}) is None


def test_expired_entries_are_dropped_on_read() -> None:
    clock = FakeClock()
    cache = ToolCache(time_fn=clock)
    cache.set("search_web", {"query": "x"}, "cached", ttl_seconds=10)
    clock.advance(11)

    cache.get("search_web", {"query": "x"})

    assert len(cache) == 0


def test_cache_default_ttl_is_one_hour() -> None:
    clock = FakeClock()
    cache = ToolCache(time_fn=clock)
    cache.set("search_web", {"query": "x"}, "cached")

    clock.advance(3599)
    assert cache.get("search_web", {"query": "x"}) == "cached"
    clock.advance(1)
    assert cache.get("search_web", {"query": "x"}) is None


def test_cache_ttl_none_never_expires() -> None:
    clock = FakeClock()
    cache = ToolCache(time_fn=clock)
    cache.set("search_web", {"query": "x"}, "cached", ttl_seconds=None)

    clock.advance(10_000_000)
    assert cache.get("search_web", {"query": "x"}) == "cached"


def test_cache_non_positive_ttl_declines_to_cache() -> None:
    cache = ToolCache()
    cache.set("search_web", {"query": "x"}, "cached", ttl_seconds=0)

    assert cache.get("search_web", {"query": "x"}) is None
    assert len(cache) == 0


def test_has_reports_liveness_without_moving_counters() -> None:
    clock = FakeClock()
    cache = ToolCache(time_fn=clock)
    cache.set("search_web", {"query": "x"}, None, ttl_seconds=10)

    # A cached None is a real hit, which `has` can see and `get` cannot.
    assert cache.has("search_web", {"query": "x"})
    assert cache.get("search_web", {"query": "x"}) is None

    clock.advance(11)
    assert not cache.has("search_web", {"query": "x"})
    assert cache.hits == 1


def test_cache_set_overwrites_an_existing_entry() -> None:
    cache = ToolCache()
    cache.set("search_web", {"query": "x"}, "first")
    cache.set("search_web", {"query": "x"}, "second")

    assert cache.get("search_web", {"query": "x"}) == "second"
    assert len(cache) == 1


def test_cache_invalidate_removes_one_entry() -> None:
    cache = ToolCache()
    cache.set("search_web", {"query": "x"}, "cached")

    assert cache.invalidate("search_web", {"query": "x"})
    assert not cache.invalidate("search_web", {"query": "x"})
    assert cache.get("search_web", {"query": "x"}) is None


def test_purge_expired_drops_only_expired_entries() -> None:
    clock = FakeClock()
    cache = ToolCache(time_fn=clock)
    cache.set("a", {}, "short", ttl_seconds=10)
    cache.set("b", {}, "long", ttl_seconds=100)
    clock.advance(11)

    assert cache.purge_expired() == 1
    assert len(cache) == 1
    assert cache.get("b", {}) == "long"


def test_cache_clear_resets_entries_and_counters() -> None:
    cache = ToolCache()
    cache.set("search_web", {"query": "x"}, "cached")
    cache.get("search_web", {"query": "x"})
    cache.get("search_web", {"query": "missing"})

    cache.clear()

    assert len(cache) == 0
    assert cache.hits == 0
    assert cache.misses == 0


# ---------------------------------------------------------------------------
# Safe execution
# ---------------------------------------------------------------------------


def test_execute_returns_a_successful_result() -> None:
    executor = SafeToolExecutor(sleep_fn=lambda _: None)
    result = executor.execute(search_web, {"query": "x"})

    assert result.tool_name == "search_web"
    assert result.result == {"query": "x", "hits": [], "limit": 10}
    assert result.error is None
    assert result.latency_ms >= 0.0


def test_execute_uses_an_explicit_tool_name_when_given() -> None:
    executor = SafeToolExecutor(sleep_fn=lambda _: None)
    result = executor.execute(
        lambda **_: "ok", {"query": "x"}, tool_name="named_tool"
    )

    assert result.tool_name == "named_tool"


def test_execute_retries_then_fails_without_raising() -> None:
    calls = []

    def always_fails(**params):
        calls.append(params)
        raise RuntimeError("upstream is down")

    slept: list[float] = []
    executor = SafeToolExecutor(
        backoff_base_seconds=0.5, sleep_fn=slept.append
    )
    result = executor.execute(always_fails, {"query": "x"}, max_retries=2)

    # Three attempts total: the first, plus two retries.
    assert len(calls) == 3
    # Backoff doubles between attempts, and there is no sleep after the last.
    assert slept == [0.5, 1.0]
    assert result.result is None
    assert result.error is not None
    assert "RuntimeError" in result.error
    assert "upstream is down" in result.error
    assert "3 attempt(s)" in result.error
    assert not requires_approval(result)


def test_execute_retries_then_succeeds() -> None:
    attempts = {"count": 0}

    def flaky(**_):
        attempts["count"] += 1
        if attempts["count"] < 3:
            raise ConnectionError("transient")
        return "recovered"

    executor = SafeToolExecutor(sleep_fn=lambda _: None)
    result = executor.execute(flaky, {}, max_retries=2)

    assert attempts["count"] == 3
    assert result.result == "recovered"
    assert result.error is None


def test_execute_with_no_retries_attempts_once() -> None:
    calls = []

    def always_fails(**_):
        calls.append(1)
        raise ValueError("nope")

    slept: list[float] = []
    executor = SafeToolExecutor(sleep_fn=slept.append)
    result = executor.execute(always_fails, {}, max_retries=0)

    assert len(calls) == 1
    assert slept == []
    assert "1 attempt(s)" in result.error


def test_execute_does_not_swallow_keyboard_interrupt() -> None:
    def interrupted(**_):
        raise KeyboardInterrupt

    executor = SafeToolExecutor(sleep_fn=lambda _: None)

    with pytest.raises(KeyboardInterrupt):
        executor.execute(interrupted, {})


def test_execute_reports_a_bad_signature_as_an_error() -> None:
    executor = SafeToolExecutor(sleep_fn=lambda _: None)
    result = executor.execute(search_web, {"wrong_param": "x"}, max_retries=0)

    assert result.result is None
    assert "TypeError" in result.error


# ---------------------------------------------------------------------------
# Approval gating
# ---------------------------------------------------------------------------


def test_confirmation_required_tools_are_not_executed() -> None:
    calls = []

    def send_email(**params):
        calls.append(params)
        return "sent"

    executor = SafeToolExecutor({"send_email"}, sleep_fn=lambda _: None)
    result = executor.execute(send_email, {"to": "a@example.com"})

    assert calls == []  # the side effect never happened
    assert result.result is None
    assert result.tool_name == "send_email"
    assert result.error.startswith(APPROVAL_REQUIRED)
    assert requires_approval(result)
    assert result.latency_ms == 0.0


def test_approval_gate_matches_the_explicit_tool_name() -> None:
    calls = []

    def implementation(**_):
        calls.append(1)
        return "ran"

    executor = SafeToolExecutor({"delete_file"}, sleep_fn=lambda _: None)
    result = executor.execute(implementation, {}, tool_name="delete_file")

    assert calls == []
    assert requires_approval(result)


def test_ungated_tools_still_execute_when_others_are_gated() -> None:
    executor = SafeToolExecutor({"send_email"}, sleep_fn=lambda _: None)
    result = executor.execute(search_web, {"query": "x"})

    assert result.error is None
    assert not requires_approval(result)


def test_requires_approval_is_false_for_ordinary_failures() -> None:
    def always_fails(**_):
        raise RuntimeError("boom")

    executor = SafeToolExecutor({"send_email"}, sleep_fn=lambda _: None)
    result = executor.execute(always_fails, {}, max_retries=0)

    assert result.error is not None
    assert not requires_approval(result)


def test_requires_approval_is_false_for_success() -> None:
    executor = SafeToolExecutor(sleep_fn=lambda _: None)

    assert not requires_approval(executor.execute(search_web, {"query": "x"}))


def test_executor_with_no_gated_tools_gates_nothing() -> None:
    executor = SafeToolExecutor()

    assert executor.requires_confirmation == set()


# ---------------------------------------------------------------------------
# Working together
# ---------------------------------------------------------------------------


def test_registry_cache_and_executor_compose() -> None:
    call_count = {"n": 0}

    def counted_search(query: str, limit: int = 10) -> dict:
        call_count["n"] += 1
        return {"query": query, "hits": ["a"]}

    registry = ToolRegistry()
    registry.register(search_schema(), counted_search)
    cache = ToolCache()
    executor = SafeToolExecutor(sleep_fn=lambda _: None)

    params = {"query": "agents"}
    for _ in range(3):
        if not cache.has("search_web", params):
            result = executor.execute(
                registry.get("search_web"), params, tool_name="search_web"
            )
            cache.set("search_web", params, result.result)

    # Three logical calls, one real one.
    assert call_count["n"] == 1
    assert cache.get("search_web", params) == {"query": "agents", "hits": ["a"]}
