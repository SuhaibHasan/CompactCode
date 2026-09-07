"""Tests for MCP tools wired into task mode -- run_task(mcp_toolset=...)
and the `compy do --mcp-config` CLI path.

Kept separate from tests/test_task_mode.py so that file stays independent
of the optional `mcp` package; this whole module is skipped if it isn't
installed.

Task mode has no interactive human, so there is no approve_fn here --
just `auto_approve_gated_calls`, a blanket per-run policy, exercised
against the real fixture MCP server.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

mcp = pytest.importorskip("mcp")

from agentmeshai.cli import main
from agentmeshai.mcp_integration import MCPServerSettings, MCPSettings, MCPToolset
from agentmeshai.task_mode import TaskSummary, run_task
from tests.test_agent import FakeClient, FakeResponse, text_block, tool_use_block

_ECHO_SERVER = str(Path(__file__).parent / "fixtures" / "mcp_echo_server.py")


def echo_server_settings(*, trusted: bool = False) -> MCPServerSettings:
    return MCPServerSettings(
        name="echo", command=sys.executable, args=[_ECHO_SERVER], trusted=trusted
    )


def sample_repo(tmp_path: Path) -> Path:
    (tmp_path / "notes.txt").write_text("hello\n")
    return tmp_path


def test_run_task_registers_mcp_tools(tmp_path) -> None:
    project = sample_repo(tmp_path)
    toolset = MCPToolset(MCPSettings(servers={"echo": echo_server_settings()}))
    try:
        toolset.connect()
        client = FakeClient([FakeResponse([text_block("done")], "end_turn")])

        summary = run_task("do nothing", project, client=client, mcp_toolset=toolset)

        assert summary.status == "COMPLETE"
    finally:
        toolset.close()


def test_run_task_calls_a_trusted_mcp_tool_without_pausing(tmp_path) -> None:
    project = sample_repo(tmp_path)
    toolset = MCPToolset(MCPSettings(servers={"echo": echo_server_settings(trusted=True)}))
    try:
        toolset.connect()
        client = FakeClient(
            [
                FakeResponse(
                    [tool_use_block("tu_1", "mcp__echo__echo", {"text": "hi"})],
                    "tool_use",
                ),
                FakeResponse([text_block("Called it.")], "end_turn"),
            ]
        )

        summary = run_task("call the echo tool", project, client=client, mcp_toolset=toolset)

        assert summary.status == "COMPLETE"
        assert summary.final_answer == "Called it."
    finally:
        toolset.close()


def test_run_task_denies_an_untrusted_mcp_tool_by_default(tmp_path) -> None:
    """No human is present in task mode, so with auto_approve_gated_calls
    left False (the default), a gated call is denied automatically rather
    than left hanging at WAITING_APPROVAL forever."""
    project = sample_repo(tmp_path)
    toolset = MCPToolset(MCPSettings(servers={"echo": echo_server_settings(trusted=False)}))
    try:
        toolset.connect()
        client = FakeClient(
            [
                FakeResponse(
                    [tool_use_block("tu_1", "mcp__echo__echo", {"text": "hi"})],
                    "tool_use",
                ),
                FakeResponse([text_block("Understood, could not call it.")], "end_turn"),
            ]
        )

        summary = run_task("call the echo tool", project, client=client, mcp_toolset=toolset)

        assert summary.status == "COMPLETE"
        assert summary.final_answer == "Understood, could not call it."
        # The denial reached the model as a normal tool_result, the same
        # way any other denied gated call does -- proven by the second
        # canned response actually being consumed (a FakeClient would
        # raise "more model calls than canned" if resume() hadn't fed
        # the denial back and continued the run).
        assert len(client.messages.calls) == 2
    finally:
        toolset.close()


def test_run_task_mcp_auto_approve_resolves_the_pause(tmp_path) -> None:
    project = sample_repo(tmp_path)
    toolset = MCPToolset(MCPSettings(servers={"echo": echo_server_settings(trusted=False)}))
    try:
        toolset.connect()
        client = FakeClient(
            [
                FakeResponse(
                    [tool_use_block("tu_1", "mcp__echo__echo", {"text": "hi"})],
                    "tool_use",
                ),
                FakeResponse([text_block("It said hi.")], "end_turn"),
            ]
        )

        summary = run_task(
            "call the echo tool",
            project,
            client=client,
            mcp_toolset=toolset,
            auto_approve_gated_calls=True,
        )

        assert summary.status == "COMPLETE"
        assert summary.final_answer == "It said hi."
    finally:
        toolset.close()


def test_run_task_resolves_multiple_pauses_in_one_run(tmp_path) -> None:
    """The resolve loop keeps going, not just once."""
    project = sample_repo(tmp_path)
    toolset = MCPToolset(MCPSettings(servers={"echo": echo_server_settings(trusted=False)}))
    try:
        toolset.connect()
        client = FakeClient(
            [
                FakeResponse(
                    [tool_use_block("tu_1", "mcp__echo__echo", {"text": "one"})],
                    "tool_use",
                ),
                FakeResponse(
                    [tool_use_block("tu_2", "mcp__echo__echo", {"text": "two"})],
                    "tool_use",
                ),
                FakeResponse([text_block("Called it twice.")], "end_turn"),
            ]
        )

        summary = run_task(
            "call the echo tool twice",
            project,
            client=client,
            mcp_toolset=toolset,
            auto_approve_gated_calls=True,
        )

        assert summary.status == "COMPLETE"
        assert summary.final_answer == "Called it twice."
    finally:
        toolset.close()


# ---------------------------------------------------------------------------
# CLI: --mcp-config / --yes
# ---------------------------------------------------------------------------


def test_cli_do_mcp_config_and_yes_flags_reach_run_task(tmp_path, monkeypatch) -> None:
    project = sample_repo(tmp_path)
    mcp_config_path = tmp_path / "mcp.json"
    mcp_config_path.write_text(
        '{"servers": {"echo": {"command": "%s", "args": ["%s"]}}}'
        % (sys.executable.replace("\\", "\\\\"), _ECHO_SERVER.replace("\\", "\\\\"))
    )
    captured = {}

    def fake_run_task(task_description, project_root, **kwargs):
        captured.update(kwargs)
        return TaskSummary(
            status="COMPLETE",
            final_answer="ok",
            files_changed=[],
            commands_run=[],
            total_input_tokens=1,
            total_output_tokens=1,
            total_cost_usd=0.0001,
            budget_exceeded=False,
        )

    monkeypatch.setattr("agentmeshai.cli.run_task", fake_run_task)

    exit_code = main(
        [
            "do",
            "call the echo tool",
            "--project-root",
            str(project),
            "--mcp-config",
            str(mcp_config_path),
            "--yes",
        ]
    )

    assert exit_code == 0
    assert captured["mcp_toolset"] is not None
    assert captured["auto_approve_gated_calls"] is True
    captured["mcp_toolset"].close()


def test_cli_do_without_mcp_config_passes_none(tmp_path, monkeypatch) -> None:
    project = sample_repo(tmp_path)
    captured = {}

    def fake_run_task(task_description, project_root, **kwargs):
        captured.update(kwargs)
        return TaskSummary(
            status="COMPLETE",
            final_answer="ok",
            files_changed=[],
            commands_run=[],
            total_input_tokens=1,
            total_output_tokens=1,
            total_cost_usd=0.0001,
            budget_exceeded=False,
        )

    monkeypatch.setattr("agentmeshai.cli.run_task", fake_run_task)

    main(["do", "task", "--project-root", str(project)])

    assert captured["mcp_toolset"] is None
    assert captured["auto_approve_gated_calls"] is False
