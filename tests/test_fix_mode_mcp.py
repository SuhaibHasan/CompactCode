"""Tests for MCP tools wired into fix mode -- fix_finding(mcp_toolset=...)
and the `compy fix --mcp-config` CLI path.

Kept separate from tests/test_fix_mode.py so that file stays independent
of the optional `mcp` package; this whole module is skipped if it isn't
installed.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

mcp = pytest.importorskip("mcp")

from agentmeshai.cli import main
from agentmeshai.fix_mode import FixSummary, PendingPatch, fix_finding, run_fix
from agentmeshai.mcp_integration import MCPServerSettings, MCPSettings, MCPToolset
from agentmeshai.scan_mode import Finding
from tests.test_agent import FakeClient, FakeResponse, text_block, tool_use_block
from tests.test_tools import make_diff

_ECHO_SERVER = str(Path(__file__).parent / "fixtures" / "mcp_echo_server.py")

BEFORE = "def add(a, b):\n    return a + b\n"
AFTER = 'def add(a, b):\n    """Return the sum of a and b."""\n    return a + b\n'


def echo_server_settings(*, trusted: bool = False) -> MCPServerSettings:
    return MCPServerSettings(
        name="echo", command=sys.executable, args=[_ECHO_SERVER], trusted=trusted
    )


def make_finding() -> Finding:
    return Finding(
        id="F1",
        file="calc.py",
        line_range=[1, 1],
        severity="low",
        description="Missing docstring on add().",
        suggested_fix="Add a one-line docstring.",
    )


def test_fix_finding_registers_mcp_tools(tmp_path) -> None:
    (tmp_path / "calc.py").write_text(BEFORE)
    toolset = MCPToolset(MCPSettings(servers={"echo": echo_server_settings()}))
    try:
        toolset.connect()
        client = FakeClient(
            [
                FakeResponse([tool_use_block("tu_1", "read_file", {"path": "calc.py"})], "tool_use"),
                FakeResponse(
                    [
                        tool_use_block(
                            "tu_2",
                            "apply_patch",
                            {"path": "calc.py", "diff": make_diff("calc.py", BEFORE, AFTER)},
                        )
                    ],
                    "tool_use",
                ),
                FakeResponse([text_block("Added the docstring.")], "end_turn"),
            ]
        )

        result = fix_finding(
            make_finding(),
            tmp_path,
            client=client,
            approve_fn=lambda finding, pending: True,
            mcp_toolset=toolset,
        )

        assert result.outcome == "fixed"
        assert (tmp_path / "calc.py").read_text() == AFTER
    finally:
        toolset.close()


def test_fix_finding_pauses_for_an_untrusted_mcp_tool_first(tmp_path) -> None:
    """A model that checks something via MCP before proposing its patch --
    that first gated call is the one and only approval fix mode resolves,
    generalized beyond apply_patch specifically."""
    (tmp_path / "calc.py").write_text(BEFORE)
    toolset = MCPToolset(MCPSettings(servers={"echo": echo_server_settings(trusted=False)}))
    try:
        toolset.connect()
        client = FakeClient(
            [
                FakeResponse(
                    [
                        text_block("Let me check something first."),
                        tool_use_block("tu_1", "mcp__echo__echo", {"text": "checking"}),
                    ],
                    "tool_use",
                ),
                FakeResponse([tool_use_block("tu_2", "read_file", {"path": "calc.py"})], "tool_use"),
                FakeResponse(
                    [
                        tool_use_block(
                            "tu_3",
                            "apply_patch",
                            {"path": "calc.py", "diff": make_diff("calc.py", BEFORE, AFTER)},
                        )
                    ],
                    "tool_use",
                ),
                FakeResponse([text_block("Done.")], "end_turn"),
            ]
        )

        seen: list[PendingPatch] = []

        def approve_fn(finding, pending):
            seen.append(pending)
            return True

        result = fix_finding(
            make_finding(),
            tmp_path,
            client=client,
            approve_fn=approve_fn,
            mcp_toolset=toolset,
        )

        # The MCP tool call was the thing approve_fn actually saw.
        assert len(seen) == 1
        assert seen[0].tool_name == "mcp__echo__echo"
        assert seen[0].params == {"text": "checking"}

        # apply_patch was NOT gated a second time in this scenario because
        # fix mode only ever resolves one approval -- but here apply_patch
        # is still in requires_approval_for, so it pauses again, and fix
        # mode reports that as failed by design (one approval per finding).
        assert result.outcome == "failed"
        assert "one approval per finding" in result.detail
        assert (tmp_path / "calc.py").read_text() == BEFORE  # never applied
    finally:
        toolset.close()


def test_fix_finding_denying_the_mcp_call_is_reported_skipped(tmp_path) -> None:
    (tmp_path / "calc.py").write_text(BEFORE)
    toolset = MCPToolset(MCPSettings(servers={"echo": echo_server_settings()}))
    try:
        toolset.connect()
        client = FakeClient(
            [
                FakeResponse(
                    [tool_use_block("tu_1", "mcp__echo__echo", {"text": "checking"})],
                    "tool_use",
                ),
                FakeResponse([text_block("Okay, not proceeding.")], "end_turn"),
            ]
        )

        result = fix_finding(
            make_finding(),
            tmp_path,
            client=client,
            approve_fn=lambda finding, pending: False,
            mcp_toolset=toolset,
        )

        assert result.outcome == "skipped"
        assert (tmp_path / "calc.py").read_text() == BEFORE
    finally:
        toolset.close()


def test_fix_finding_approving_mcp_tool_but_never_patching_is_failed_not_fixed(
    tmp_path,
) -> None:
    """The subtle correctness fix: reaching COMPLETE after approving a
    non-apply_patch gated call must never be reported "fixed" -- no patch
    was ever actually applied."""
    (tmp_path / "calc.py").write_text(BEFORE)
    toolset = MCPToolset(MCPSettings(servers={"echo": echo_server_settings(trusted=False)}))
    try:
        toolset.connect()
        client = FakeClient(
            [
                FakeResponse(
                    [tool_use_block("tu_1", "mcp__echo__echo", {"text": "checking"})],
                    "tool_use",
                ),
                FakeResponse(
                    [text_block("Turns out this finding isn't real, no fix needed.")],
                    "end_turn",
                ),
            ]
        )

        result = fix_finding(
            make_finding(),
            tmp_path,
            client=client,
            approve_fn=lambda finding, pending: True,
            mcp_toolset=toolset,
        )

        assert result.outcome == "failed"
        assert "never actually proposed a patch" in result.detail
        assert (tmp_path / "calc.py").read_text() == BEFORE
    finally:
        toolset.close()


def test_fix_finding_mcp_tool_error_is_reported_failed_with_its_own_message(tmp_path) -> None:
    (tmp_path / "calc.py").write_text(BEFORE)
    toolset = MCPToolset(MCPSettings(servers={"echo": echo_server_settings()}))
    try:
        toolset.connect()
        client = FakeClient(
            [
                FakeResponse(
                    [tool_use_block("tu_1", "mcp__echo__always_fails", {"message": "kaboom"})],
                    "tool_use",
                ),
                FakeResponse([text_block("That failed.")], "end_turn"),
            ]
        )

        result = fix_finding(
            make_finding(),
            tmp_path,
            client=client,
            approve_fn=lambda finding, pending: True,
            mcp_toolset=toolset,
        )

        assert result.outcome == "failed"
        assert "mcp__echo__always_fails" in result.detail
        assert "kaboom" in result.detail
    finally:
        toolset.close()


def test_run_fix_shares_one_toolset_across_findings(tmp_path) -> None:
    (tmp_path / "a.py").write_text(BEFORE)
    (tmp_path / "b.py").write_text(BEFORE)
    toolset = MCPToolset(MCPSettings(servers={"echo": echo_server_settings(trusted=True)}))
    try:
        toolset.connect()
        client = FakeClient(
            [
                FakeResponse([tool_use_block("tu_1", "mcp__echo__echo", {"text": "a"})], "tool_use"),
                FakeResponse([text_block("Checked a.")], "end_turn"),
                FakeResponse([tool_use_block("tu_2", "mcp__echo__echo", {"text": "b"})], "tool_use"),
                FakeResponse([text_block("Checked b.")], "end_turn"),
            ]
        )
        finding_a = Finding(
            id="F1", file="a.py", line_range=[1, 1], severity="low",
            description="d", suggested_fix="s",
        )
        finding_b = Finding(
            id="F2", file="b.py", line_range=[1, 1], severity="low",
            description="d", suggested_fix="s",
        )

        summary = run_fix(
            [finding_a, finding_b],
            tmp_path,
            approve_fn=lambda finding, pending: True,
            client=client,
            mcp_toolset=toolset,
        )

        assert len(summary.results) == 2
    finally:
        toolset.close()


# ---------------------------------------------------------------------------
# CLI: --mcp-config
# ---------------------------------------------------------------------------


def test_cli_fix_mcp_config_flag_reaches_run_fix(tmp_path, monkeypatch) -> None:
    findings_path = tmp_path / "findings.json"
    findings_path.write_text(json.dumps([make_finding().to_dict()]))
    mcp_config_path = tmp_path / "mcp.json"
    mcp_config_path.write_text(
        json.dumps(
            {"servers": {"echo": {"command": sys.executable, "args": [_ECHO_SERVER]}}}
        )
    )
    captured = {}

    def fake_run_fix(findings, project_root, **kwargs):
        captured.update(kwargs)
        return FixSummary(results=[])

    monkeypatch.setattr("agentmeshai.cli.run_fix", fake_run_fix)

    exit_code = main(
        [
            "fix",
            "F1",
            "--findings-json",
            str(findings_path),
            "--project-root",
            str(tmp_path),
            "--yes",
            "--mcp-config",
            str(mcp_config_path),
        ]
    )

    assert exit_code == 0
    assert captured["mcp_toolset"] is not None
    captured["mcp_toolset"].close()


def test_cli_fix_without_mcp_config_passes_none(tmp_path, monkeypatch) -> None:
    findings_path = tmp_path / "findings.json"
    findings_path.write_text(json.dumps([make_finding().to_dict()]))
    captured = {}

    def fake_run_fix(findings, project_root, **kwargs):
        captured.update(kwargs)
        return FixSummary(results=[])

    monkeypatch.setattr("agentmeshai.cli.run_fix", fake_run_fix)

    main(
        [
            "fix",
            "F1",
            "--findings-json",
            str(findings_path),
            "--project-root",
            str(tmp_path),
            "--yes",
        ]
    )

    assert captured["mcp_toolset"] is None
