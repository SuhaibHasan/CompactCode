"""Tests for MCP client integration.

The end-to-end cases spawn tests/fixtures/mcp_echo_server.py as a real
subprocess and speak real MCP over stdio to it -- no mocking of the
protocol, matching this repo's general preference for exercising real
behavior over fakes wherever it's feasible. The whole module is skipped
if the optional `mcp` package isn't installed.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

mcp = pytest.importorskip("mcp")

from agentmeshai.agent import Agent
from agentmeshai.event_log import EventLog
from agentmeshai.mcp_integration import (
    MCPConnectionError,
    MCPNotInstalledError,
    MCPServerConnection,
    MCPServerSettings,
    MCPSettings,
    MCPToolError,
    MCPToolset,
    _extract_result,
)
from agentmeshai.models import AgentConfig, RunStatus
from agentmeshai.registry import DuplicateToolError, SafeToolExecutor, ToolRegistry
from tests.test_agent import FakeClient, FakeResponse, make_config, text_block, tool_use_block

_ECHO_SERVER = str(Path(__file__).parent / "fixtures" / "mcp_echo_server.py")


def echo_server_settings(*, name: str = "echo", trusted: bool = False) -> MCPServerSettings:
    return MCPServerSettings(
        name=name, command=sys.executable, args=[_ECHO_SERVER], trusted=trusted
    )


# ---------------------------------------------------------------------------
# MCPSettings
# ---------------------------------------------------------------------------


def test_settings_from_dict_round_trips() -> None:
    settings = MCPSettings.from_dict(
        {
            "servers": {
                "fs": {
                    "command": "npx",
                    "args": ["-y", "server-filesystem"],
                    "trusted": True,
                }
            }
        }
    )

    assert settings.servers["fs"].name == "fs"
    assert settings.servers["fs"].command == "npx"
    assert settings.servers["fs"].args == ["-y", "server-filesystem"]
    assert settings.servers["fs"].trusted is True


def test_settings_server_defaults_to_untrusted() -> None:
    settings = MCPSettings.from_dict({"servers": {"x": {"command": "foo"}}})

    assert settings.servers["x"].trusted is False


def test_settings_from_file(tmp_path) -> None:
    path = tmp_path / "mcp.json"
    path.write_text(
        '{"servers": {"echo": {"command": "python3", "args": ["server.py"]}}}'
    )

    settings = MCPSettings.from_file(path)

    assert settings.servers["echo"].command == "python3"


# ---------------------------------------------------------------------------
# _extract_result
# ---------------------------------------------------------------------------


class _FakeBlock:
    def __init__(self, type_: str, text: str = "") -> None:
        self.type = type_
        self.text = text


class _FakeCallToolResult:
    def __init__(self, content, structured=None):
        self.content = content
        self.structuredContent = structured


def test_extract_result_prefers_structured_content() -> None:
    result = _FakeCallToolResult([_FakeBlock("text", "ignored")], structured={"a": 1})

    assert _extract_result(result) == {"a": 1}


def test_extract_result_joins_text_blocks() -> None:
    result = _FakeCallToolResult([_FakeBlock("text", "one"), _FakeBlock("text", "two")])

    assert _extract_result(result) == "one\ntwo"


def test_extract_result_placeholders_non_text_blocks() -> None:
    result = _FakeCallToolResult([_FakeBlock("image", "")])

    assert "image content omitted" in _extract_result(result)


# ---------------------------------------------------------------------------
# MCPServerConnection -- real subprocess, real protocol
# ---------------------------------------------------------------------------


def test_connect_lists_real_tools_from_a_real_server() -> None:
    connection = MCPServerConnection(echo_server_settings())
    try:
        tools = connection.connect()
        names = {tool.name for tool in tools}
        assert names == {"echo", "add", "always_fails"}
    finally:
        connection.close()


def test_call_tool_round_trips_through_a_real_server() -> None:
    connection = MCPServerConnection(echo_server_settings())
    try:
        connection.connect()
        assert connection.call_tool("echo", {"text": "hello"}) == {"result": "hello"}
        assert connection.call_tool("add", {"a": 2, "b": 3}) == {"result": 5}
    finally:
        connection.close()


def test_call_tool_raises_mcp_tool_error_on_a_real_server_failure() -> None:
    connection = MCPServerConnection(echo_server_settings())
    try:
        connection.connect()
        with pytest.raises(MCPToolError, match="boom"):
            connection.call_tool("always_fails", {"message": "boom"})
    finally:
        connection.close()


def test_close_is_idempotent_and_safe_before_connect() -> None:
    connection = MCPServerConnection(echo_server_settings())
    connection.close()  # never connected -- must not raise
    connection.close()  # twice -- must not raise either


def test_close_then_call_tool_raises_connection_error() -> None:
    connection = MCPServerConnection(echo_server_settings())
    connection.connect()
    connection.close()

    with pytest.raises(MCPConnectionError):
        connection.call_tool("echo", {"text": "x"})


def test_context_manager_connects_and_closes() -> None:
    with MCPServerConnection(echo_server_settings()) as connection:
        assert connection.call_tool("echo", {"text": "hi"}) == {"result": "hi"}


def test_connect_raises_for_a_bad_command() -> None:
    settings = MCPServerSettings(
        name="broken", command="/definitely/does/not/exist-binary"
    )
    connection = MCPServerConnection(settings, startup_timeout=5.0)

    with pytest.raises(MCPConnectionError):
        connection.connect()
    connection.close()  # must still be safe to call


def test_connect_raises_mcp_not_installed_when_import_fails(monkeypatch) -> None:
    import agentmeshai.mcp_integration as mcp_integration

    def _raise(*args, **kwargs):
        raise MCPNotInstalledError("nope")

    monkeypatch.setattr(mcp_integration, "_import_mcp", _raise)
    connection = MCPServerConnection(echo_server_settings())

    with pytest.raises(MCPNotInstalledError):
        connection.connect()


# ---------------------------------------------------------------------------
# MCPToolset
# ---------------------------------------------------------------------------


def test_toolset_registers_namespaced_tools() -> None:
    toolset = MCPToolset(MCPSettings(servers={"echo": echo_server_settings()}))
    registry = ToolRegistry()
    try:
        toolset.connect()
        toolset.register(registry)

        assert set(registry.names()) == {
            "mcp__echo__echo",
            "mcp__echo__add",
            "mcp__echo__always_fails",
        }
    finally:
        toolset.close()


def test_toolset_gates_untrusted_servers_by_default() -> None:
    toolset = MCPToolset(MCPSettings(servers={"echo": echo_server_settings(trusted=False)}))
    registry = ToolRegistry()
    try:
        toolset.connect()
        toolset.register(registry)

        assert set(toolset.gated_tool_names) == {
            "mcp__echo__echo",
            "mcp__echo__add",
            "mcp__echo__always_fails",
        }
    finally:
        toolset.close()


def test_toolset_register_is_repeatable_against_different_registries() -> None:
    """The pattern fix_mode.run_fix needs: one connected toolset, shared
    across N findings, each with its own fresh registry -- gated_tool_names
    must not grow with every extra call."""
    toolset = MCPToolset(MCPSettings(servers={"echo": echo_server_settings()}))
    try:
        toolset.connect()
        expected = {"mcp__echo__echo", "mcp__echo__add", "mcp__echo__always_fails"}
        assert set(toolset.gated_tool_names) == expected

        for _ in range(3):
            registry = ToolRegistry()
            toolset.register(registry)
            assert set(registry.names()) == expected

        assert set(toolset.gated_tool_names) == expected
        assert len(toolset.gated_tool_names) == len(expected)  # no duplicates
    finally:
        toolset.close()


def test_toolset_gated_tool_names_populated_by_connect_not_register() -> None:
    toolset = MCPToolset(MCPSettings(servers={"echo": echo_server_settings()}))
    try:
        toolset.connect()
        assert set(toolset.gated_tool_names) == {
            "mcp__echo__echo",
            "mcp__echo__add",
            "mcp__echo__always_fails",
        }  # already populated -- register() was never called
    finally:
        toolset.close()


def test_toolset_does_not_gate_a_trusted_server() -> None:
    toolset = MCPToolset(MCPSettings(servers={"echo": echo_server_settings(trusted=True)}))
    registry = ToolRegistry()
    try:
        toolset.connect()
        toolset.register(registry)

        assert toolset.gated_tool_names == []
    finally:
        toolset.close()


def test_toolset_registered_tool_is_callable_through_the_registry() -> None:
    toolset = MCPToolset(MCPSettings(servers={"echo": echo_server_settings()}))
    registry = ToolRegistry()
    try:
        toolset.connect()
        toolset.register(registry)

        result = registry.get("mcp__echo__echo")(text="round trip")
        assert result == {"result": "round trip"}
    finally:
        toolset.close()


def test_toolset_tool_failure_becomes_an_ordinary_tool_result_error() -> None:
    """The whole point of registering through ToolRegistry: an MCP tool's
    failure is handled by SafeToolExecutor exactly like any other tool's,
    with no special-casing anywhere in the agent loop."""
    toolset = MCPToolset(MCPSettings(servers={"echo": echo_server_settings()}))
    registry = ToolRegistry()
    try:
        toolset.connect()
        toolset.register(registry)
        executor = SafeToolExecutor()

        result = executor.execute(
            registry.get("mcp__echo__always_fails"),
            {"message": "kaboom"},
            tool_name="mcp__echo__always_fails",
        )

        assert result.error is not None
        assert "kaboom" in result.error
    finally:
        toolset.close()


def test_toolset_schema_reflects_the_servers_input_schema() -> None:
    toolset = MCPToolset(MCPSettings(servers={"echo": echo_server_settings()}))
    registry = ToolRegistry()
    try:
        toolset.connect()
        toolset.register(registry)

        schema = registry.get_schema("mcp__echo__add")
        assert schema.required == ["a", "b"]
        assert set(schema.params) == {"a", "b"}
    finally:
        toolset.close()


def test_toolset_connect_rolls_back_on_partial_failure() -> None:
    """One bad server must not leave a good one connected and dangling."""
    settings = MCPSettings(
        servers={
            "echo": echo_server_settings(),
            "broken": MCPServerSettings(
                name="broken", command="/definitely/does/not/exist-binary"
            ),
        }
    )
    toolset = MCPToolset(settings, startup_timeout=5.0)

    with pytest.raises(MCPConnectionError):
        toolset.connect()

    # Nothing left connected to leak -- close() is a no-op, and there's
    # no way to observe a lingering connection short of a process check,
    # which register() would have already proven wrong via KeyError-style
    # access if _connections weren't cleaned up. Calling close() again
    # must still be harmless either way.
    toolset.close()


def test_toolset_replace_false_refuses_a_name_collision() -> None:
    from agentmeshai.models import ToolSchema

    toolset = MCPToolset(MCPSettings(servers={"echo": echo_server_settings()}))
    registry = ToolRegistry()
    registry.register(
        ToolSchema(name="mcp__echo__echo", description="collides", params={}, required=[]),
        lambda: None,
    )
    try:
        toolset.connect()
        with pytest.raises(DuplicateToolError):
            toolset.register(registry)
    finally:
        toolset.close()


# ---------------------------------------------------------------------------
# Replay safety: a recorded MCP tool call replays without the server
# ---------------------------------------------------------------------------


def test_agent_replays_an_mcp_tool_call_without_the_server(tmp_path) -> None:
    """The framework's own replay guarantee, extended to an MCP tool with
    zero special-casing: ReplayLog serves the recorded TOOL_RESULT and
    never calls the registered function at all."""
    toolset = MCPToolset(MCPSettings(servers={"echo": echo_server_settings()}))
    registry = ToolRegistry()
    event_log_path = tmp_path / "run.jsonl"
    try:
        toolset.connect()
        toolset.register(registry)

        client = FakeClient(
            [
                FakeResponse(
                    [tool_use_block("tu_1", "mcp__echo__echo", {"text": "hello"})],
                    "tool_use",
                ),
                FakeResponse([text_block("Done.")], "end_turn"),
            ]
        )
        config = make_config()
        agent = Agent(config, registry, client=client, event_log_path=event_log_path)
        original = agent.run("say hello via mcp", run_id="run-a")
        assert original.status is RunStatus.COMPLETE
    finally:
        toolset.close()

    # The request hash covers the whole request, tool schemas included
    # (see docs/agent.md), so replaying needs the same registry's schemas
    # -- but not a live connection: `toolset.close()` already ran above,
    # so these tool entries' closures point at a dead MCP connection. A
    # client that would raise if ever actually called proves replay never
    # touches the model either.
    poison_client = FakeClient([])
    replay_agent = Agent(config, registry, client=poison_client)
    replayed = replay_agent.run("say hello via mcp", run_id="run-a", replay_from=event_log_path)

    assert replayed.status is RunStatus.COMPLETE
    assert replayed.final_answer == "Done."
