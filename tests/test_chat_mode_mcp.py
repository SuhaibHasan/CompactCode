"""Tests for MCP tools wired into chat mode -- ChatSession(mcp_toolset=...)
and the `compy chat --mcp-config` CLI path.

Kept separate from tests/test_chat_mode.py so that file (and the rest of
chat mode) stays independent of the optional `mcp` package; this whole
module is skipped if it isn't installed.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

mcp = pytest.importorskip("mcp")

from agentmeshai.chat_mode import ChatSession, PendingChatApproval
from agentmeshai.cli import main
from agentmeshai.mcp_integration import MCPServerSettings, MCPSettings, MCPToolset
from agentmeshai.models import RunStatus
from tests.test_agent import FakeClient, FakeResponse, text_block, tool_use_block

_ECHO_SERVER = str(Path(__file__).parent / "fixtures" / "mcp_echo_server.py")


def echo_server_settings(*, trusted: bool = False) -> MCPServerSettings:
    return MCPServerSettings(
        name="echo", command=sys.executable, args=[_ECHO_SERVER], trusted=trusted
    )


def sample_repo(tmp_path):
    (tmp_path / "notes.txt").write_text("hello\n")
    return tmp_path


# ---------------------------------------------------------------------------
# ChatSession(mcp_toolset=...)
# ---------------------------------------------------------------------------


def test_chat_session_registers_mcp_tools(tmp_path) -> None:
    project = sample_repo(tmp_path)
    toolset = MCPToolset(MCPSettings(servers={"echo": echo_server_settings()}))
    try:
        toolset.connect()
        client = FakeClient([FakeResponse([text_block("hi")], "end_turn")])
        session = ChatSession(project, client=client, mcp_toolset=toolset)

        assert "mcp__echo__echo" in session.agent.registry.names()
        assert "mcp__echo__add" in session.agent.registry.names()
    finally:
        toolset.close()


def test_chat_session_calls_a_trusted_mcp_tool_without_pausing(tmp_path) -> None:
    project = sample_repo(tmp_path)
    toolset = MCPToolset(MCPSettings(servers={"echo": echo_server_settings(trusted=True)}))
    try:
        toolset.connect()
        client = FakeClient(
            [
                FakeResponse(
                    [tool_use_block("tu_1", "mcp__echo__echo", {"text": "hello"})],
                    "tool_use",
                ),
                FakeResponse([text_block("It said hello.")], "end_turn"),
            ]
        )
        session = ChatSession(project, client=client, mcp_toolset=toolset)

        state = session.send("call the echo tool")

        assert state.status is RunStatus.COMPLETE
        assert state.final_answer == "It said hello."
    finally:
        toolset.close()


def test_chat_session_pauses_for_an_untrusted_mcp_tool(tmp_path) -> None:
    project = sample_repo(tmp_path)
    toolset = MCPToolset(MCPSettings(servers={"echo": echo_server_settings(trusted=False)}))
    try:
        toolset.connect()
        client = FakeClient(
            [
                FakeResponse(
                    [
                        text_block("I'll call the echo tool."),
                        tool_use_block("tu_1", "mcp__echo__echo", {"text": "hello"}),
                    ],
                    "tool_use",
                ),
                FakeResponse([text_block("Done.")], "end_turn"),
            ]
        )
        session = ChatSession(project, client=client, mcp_toolset=toolset)

        seen: list[PendingChatApproval] = []

        def approve_fn(pending):
            seen.append(pending)
            return True

        state = session.send("call the echo tool", approve_fn=approve_fn)

        assert state.status is RunStatus.COMPLETE
        assert len(seen) == 1
        assert seen[0].tool_name == "mcp__echo__echo"
        assert seen[0].params == {"text": "hello"}
        assert "echo" in seen[0].reasoning.lower()
    finally:
        toolset.close()


def test_chat_session_denying_an_mcp_tool_call_feeds_back_a_denial(tmp_path) -> None:
    project = sample_repo(tmp_path)
    toolset = MCPToolset(MCPSettings(servers={"echo": echo_server_settings()}))
    try:
        toolset.connect()
        client = FakeClient(
            [
                FakeResponse(
                    [tool_use_block("tu_1", "mcp__echo__echo", {"text": "hello"})],
                    "tool_use",
                ),
                FakeResponse([text_block("Understood, not calling it.")], "end_turn"),
            ]
        )
        session = ChatSession(project, client=client, mcp_toolset=toolset)

        state = session.send("call the echo tool", approve_fn=lambda pending: False)

        assert state.status is RunStatus.COMPLETE
        assert state.final_answer == "Understood, not calling it."
    finally:
        toolset.close()


def test_chat_session_auto_approve_does_not_bypass_mcp_gating(tmp_path) -> None:
    """auto_approve is documented as apply_patch-only; it must not also
    silently open the gate for an untrusted MCP server's tools -- proven
    here by the approve_fn callback actually being invoked despite
    auto_approve=True (for apply_patch, with auto_approve=True, the gate
    never engages at all, so no callback would ever fire)."""
    project = sample_repo(tmp_path)
    toolset = MCPToolset(MCPSettings(servers={"echo": echo_server_settings(trusted=False)}))
    try:
        toolset.connect()
        client = FakeClient(
            [
                FakeResponse(
                    [tool_use_block("tu_1", "mcp__echo__echo", {"text": "hello"})],
                    "tool_use",
                ),
                FakeResponse([text_block("Okay, not calling it.")], "end_turn"),
            ]
        )
        session = ChatSession(project, client=client, auto_approve=True, mcp_toolset=toolset)

        seen: list[PendingChatApproval] = []

        def approve_fn(pending):
            seen.append(pending)
            return False

        state = session.send("call the echo tool", approve_fn=approve_fn)

        assert len(seen) == 1
        assert seen[0].tool_name == "mcp__echo__echo"
        assert state.status is RunStatus.COMPLETE
    finally:
        toolset.close()


# ---------------------------------------------------------------------------
# CLI: --mcp-config
# ---------------------------------------------------------------------------


def test_cli_mcp_config_flag_wires_a_real_server(tmp_path, monkeypatch, capsys) -> None:
    project = sample_repo(tmp_path)
    mcp_config_path = tmp_path / "mcp.json"
    mcp_config_path.write_text(
        json.dumps(
            {
                "servers": {
                    "echo": {
                        "command": sys.executable,
                        "args": [_ECHO_SERVER],
                        "trusted": True,
                    }
                }
            }
        )
    )

    client = FakeClient(
        [
            FakeResponse(
                [tool_use_block("tu_1", "mcp__echo__echo", {"text": "hi"})], "tool_use"
            ),
            FakeResponse([text_block("Called it.")], "end_turn"),
        ]
    )

    def fake_chat_session(project_root, **kwargs):
        return ChatSession(project_root, client=client, **{k: v for k, v in kwargs.items() if k != "client"})

    monkeypatch.setattr("agentmeshai.cli.ChatSession", fake_chat_session)
    inputs = iter(["call the echo tool", "/exit"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(inputs))

    exit_code = main(
        [
            "chat",
            "--project-root",
            str(project),
            "--no-stream",
            "--mcp-config",
            str(mcp_config_path),
        ]
    )

    out = capsys.readouterr().out
    assert exit_code == 0
    assert "assistant> Called it." in out


def test_cli_mcp_config_closes_the_toolset_on_exit(tmp_path, monkeypatch) -> None:
    """The real proof this doesn't leak the subprocess: a second toolset
    can immediately reconnect the same server after the CLI call returns
    (nothing about the previous connection is still holding it open in a
    way that would make this hang or fail)."""
    project = sample_repo(tmp_path)
    mcp_config_path = tmp_path / "mcp.json"
    mcp_config_path.write_text(
        json.dumps(
            {"servers": {"echo": {"command": sys.executable, "args": [_ECHO_SERVER]}}}
        )
    )
    client = FakeClient([])

    def fake_chat_session(project_root, **kwargs):
        return ChatSession(project_root, client=client, **{k: v for k, v in kwargs.items() if k != "client"})

    monkeypatch.setattr("agentmeshai.cli.ChatSession", fake_chat_session)
    monkeypatch.setattr("builtins.input", lambda prompt="": (_ for _ in ()).throw(EOFError))

    main(["chat", "--project-root", str(project), "--mcp-config", str(mcp_config_path)])

    from agentmeshai.mcp_integration import MCPServerConnection

    reconnect = MCPServerConnection(
        MCPServerSettings(name="echo", command=sys.executable, args=[_ECHO_SERVER])
    )
    try:
        reconnect.connect()
        assert reconnect.call_tool("echo", {"text": "still works"}) == {
            "result": "still works"
        }
    finally:
        reconnect.close()
