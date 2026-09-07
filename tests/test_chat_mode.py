"""Integration tests for chat mode (Step 7): `ChatSession` and the
`compy chat` REPL.

The build sequence's own spec: simulate a short multi-turn session (2-3
user inputs) and confirm context/history persists correctly across
turns. No real API call — a fake client cans each turn, and approval
decisions are plain callbacks rather than real stdin.
"""

from __future__ import annotations

import json
import queue
import time

import pytest

from agentmeshai.chat_mode import ChatSession, ChatSessionSummary
from agentmeshai.cli import (
    _STDIN_CLOSED,
    _get_next_line,
    _make_cancel_check,
    _queued_read_line,
    _start_stdin_reader,
    format_chat_summary,
    main,
)
from agentmeshai.models import RunStatus
from tests.test_agent import FakeClient, FakeResponse, text_block, tool_use_block
from tests.test_tools import make_diff


def sample_repo(tmp_path):
    (tmp_path / "notes.txt").write_text("hello\n")
    return tmp_path


# ---------------------------------------------------------------------------
# The build sequence's own scenario: multi-turn history persistence
# ---------------------------------------------------------------------------


def test_chat_session_persists_history_across_three_turns(tmp_path) -> None:
    project = sample_repo(tmp_path)
    before = "hello\n"
    after = "hello\ngoodbye\n"

    client = FakeClient(
        [
            # Turn 1: "What's in notes.txt?"
            FakeResponse([tool_use_block("tu_1", "read_file", {"path": "notes.txt"})], "tool_use"),
            FakeResponse([text_block("It contains: hello")], "end_turn"),
            # Turn 2: "Add a line saying goodbye"
            FakeResponse(
                [
                    tool_use_block(
                        "tu_2",
                        "apply_patch",
                        {"path": "notes.txt", "diff": make_diff("notes.txt", before, after)},
                    )
                ],
                "tool_use",
            ),
            FakeResponse([text_block("Added 'goodbye'.")], "end_turn"),
            # Turn 3: "What did I just ask you to do?" -- needs turn 1+2's
            # history to answer correctly.
            FakeResponse(
                [text_block("You asked me to add a line saying goodbye to notes.txt, which I did.")],
                "end_turn",
            ),
        ]
    )

    session = ChatSession(project, client=client, auto_approve=True)

    state1 = session.send("What's in notes.txt?")
    assert state1.status is RunStatus.COMPLETE
    assert state1.final_answer == "It contains: hello"

    state2 = session.send("Add a line saying goodbye")
    assert (project / "notes.txt").read_text() == after

    state3 = session.send("What did I just ask you to do?")
    assert "goodbye" in state3.final_answer.lower()

    # Context/history genuinely persists: turn 3's request carries the
    # full conversation, not just its own new user message.
    turn3_request = client.messages.calls[-1]
    assert len(turn3_request["messages"]) > 1
    serialized = json.dumps(turn3_request["messages"])
    assert "hello" in serialized
    assert "goodbye" in serialized

    summary = session.summary()
    assert summary.turns == 3
    assert summary.files_touched == ["notes.txt"]
    assert summary.total_input_tokens > 0
    assert summary.total_output_tokens > 0
    assert summary.total_cost_usd > 0


# ---------------------------------------------------------------------------
# Approval gate: default prompt, auto-approve, rejection
# ---------------------------------------------------------------------------


def test_chat_session_prompts_for_approval_by_default(tmp_path) -> None:
    project = sample_repo(tmp_path)
    before = "hello\n"
    after = "hello\ngoodbye\n"
    client = FakeClient(
        [
            FakeResponse([tool_use_block("tu_0", "read_file", {"path": "notes.txt"})], "tool_use"),
            FakeResponse(
                [
                    text_block("I'll add a goodbye line."),
                    tool_use_block(
                        "tu_1",
                        "apply_patch",
                        {"path": "notes.txt", "diff": make_diff("notes.txt", before, after)},
                    ),
                ],
                "tool_use",
            ),
            FakeResponse([text_block("Done.")], "end_turn"),
        ]
    )
    session = ChatSession(project, client=client)  # auto_approve defaults to False

    seen = []

    def approve_fn(pending):
        seen.append(pending)
        return True

    state = session.send("add a goodbye line", approve_fn=approve_fn)

    assert state.status is RunStatus.COMPLETE
    assert (project / "notes.txt").read_text() == after
    assert len(seen) == 1
    assert "goodbye" in seen[0].diff
    assert "goodbye" in seen[0].reasoning.lower()


def test_chat_session_rejection_leaves_file_untouched(tmp_path) -> None:
    project = sample_repo(tmp_path)
    before = "hello\n"
    after = "hello\ngoodbye\n"
    client = FakeClient(
        [
            FakeResponse(
                [
                    tool_use_block(
                        "tu_1",
                        "apply_patch",
                        {"path": "notes.txt", "diff": make_diff("notes.txt", before, after)},
                    )
                ],
                "tool_use",
            ),
            FakeResponse([text_block("Understood, I will not change it.")], "end_turn"),
        ]
    )
    session = ChatSession(project, client=client)

    state = session.send("add a goodbye line", approve_fn=lambda pending: False)

    assert state.status is RunStatus.COMPLETE
    assert (project / "notes.txt").read_text() == before
    assert session.summary().files_touched == []


def test_chat_session_auto_approve_never_prompts(tmp_path) -> None:
    project = sample_repo(tmp_path)
    before = "hello\n"
    after = "hello\ngoodbye\n"
    client = FakeClient(
        [
            FakeResponse([tool_use_block("tu_0", "read_file", {"path": "notes.txt"})], "tool_use"),
            FakeResponse(
                [
                    tool_use_block(
                        "tu_1",
                        "apply_patch",
                        {"path": "notes.txt", "diff": make_diff("notes.txt", before, after)},
                    )
                ],
                "tool_use",
            ),
            FakeResponse([text_block("Done.")], "end_turn"),
        ]
    )
    session = ChatSession(project, client=client, auto_approve=True)

    # No approve_fn given at all -- auto_approve means the gate never
    # engages, so there's nothing to call back for.
    state = session.send("add a goodbye line")

    assert state.status is RunStatus.COMPLETE
    assert (project / "notes.txt").read_text() == after


def test_chat_session_missing_approve_fn_denies_by_default(tmp_path) -> None:
    """A pause with no approve_fn given is a rejection, not a hang."""
    project = sample_repo(tmp_path)
    before = "hello\n"
    after = "hello\ngoodbye\n"
    client = FakeClient(
        [
            FakeResponse(
                [
                    tool_use_block(
                        "tu_1",
                        "apply_patch",
                        {"path": "notes.txt", "diff": make_diff("notes.txt", before, after)},
                    )
                ],
                "tool_use",
            ),
            FakeResponse([text_block("Okay.")], "end_turn"),
        ]
    )
    session = ChatSession(project, client=client)

    state = session.send("add a goodbye line")  # no approve_fn

    assert state.status is RunStatus.COMPLETE
    assert (project / "notes.txt").read_text() == before


def test_chat_session_handles_multiple_pauses_in_one_turn(tmp_path) -> None:
    """Unlike fix mode's one-approval-per-finding limit, a chat session can
    prompt more than once in a single turn -- a human is actively present."""
    (tmp_path / "a.txt").write_text("a\n")
    (tmp_path / "b.txt").write_text("b\n")
    client = FakeClient(
        [
            FakeResponse([tool_use_block("tu_1", "read_file", {"path": "a.txt"})], "tool_use"),
            FakeResponse(
                [
                    tool_use_block(
                        "tu_2", "apply_patch", {"path": "a.txt", "diff": make_diff("a.txt", "a\n", "a\nz\n")}
                    )
                ],
                "tool_use",
            ),
            FakeResponse([tool_use_block("tu_3", "read_file", {"path": "b.txt"})], "tool_use"),
            FakeResponse(
                [
                    tool_use_block(
                        "tu_4", "apply_patch", {"path": "b.txt", "diff": make_diff("b.txt", "b\n", "b\nz\n")}
                    )
                ],
                "tool_use",
            ),
            FakeResponse([text_block("Updated both files.")], "end_turn"),
        ]
    )
    session = ChatSession(tmp_path, client=client)

    approvals = []

    def approve_fn(pending):
        approvals.append(pending.path)
        return True

    state = session.send("update both files", approve_fn=approve_fn)

    assert state.status is RunStatus.COMPLETE
    assert approvals == ["a.txt", "b.txt"]
    assert (tmp_path / "a.txt").read_text() == "a\nz\n"
    assert (tmp_path / "b.txt").read_text() == "b\nz\n"
    assert session.summary().files_touched == ["a.txt", "b.txt"]


# ---------------------------------------------------------------------------
# Streaming
# ---------------------------------------------------------------------------


def test_chat_session_stream_callback_receives_incremental_text(tmp_path) -> None:
    project = sample_repo(tmp_path)
    client = FakeClient([FakeResponse([text_block("hello there")], "end_turn")])
    chunks: list[str] = []
    session = ChatSession(project, client=client, stream_callback=chunks.append)

    state = session.send("hi")

    assert state.status is RunStatus.COMPLETE
    assert state.final_answer == "hello there"
    assert len(chunks) > 1
    assert "".join(chunks) == "hello there"


def test_chat_session_without_stream_callback_streams_nothing(tmp_path) -> None:
    project = sample_repo(tmp_path)
    client = FakeClient([FakeResponse([text_block("hello there")], "end_turn")])
    session = ChatSession(project, client=client)  # stream_callback omitted

    state = session.send("hi")

    assert state.status is RunStatus.COMPLETE
    assert state.final_answer == "hello there"


def test_cli_chat_repl_streams_the_answer_by_default(tmp_path, monkeypatch, capsys) -> None:
    project = sample_repo(tmp_path)
    client = FakeClient([FakeResponse([text_block("streamed answer")], "end_turn")])

    def fake_chat_session(project_root, **kwargs):
        return ChatSession(project_root, client=client, **{k: v for k, v in kwargs.items() if k != "client"})

    monkeypatch.setattr("agentmeshai.cli.ChatSession", fake_chat_session)
    inputs = iter(["hello", "/exit"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(inputs))

    exit_code = main(["chat", "--project-root", str(project), "--auto-approve"])

    out = capsys.readouterr().out
    assert exit_code == 0
    assert "assistant> streamed answer" in out


def test_cli_chat_repl_no_stream_prints_the_full_answer_at_once(
    tmp_path, monkeypatch, capsys
) -> None:
    project = sample_repo(tmp_path)
    client = FakeClient([FakeResponse([text_block("full answer")], "end_turn")])

    def fake_chat_session(project_root, **kwargs):
        assert kwargs.get("stream_callback") is None  # --no-stream reaches ChatSession
        return ChatSession(project_root, client=client, **{k: v for k, v in kwargs.items() if k != "client"})

    monkeypatch.setattr("agentmeshai.cli.ChatSession", fake_chat_session)
    inputs = iter(["hello", "/exit"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(inputs))

    exit_code = main(
        ["chat", "--project-root", str(project), "--auto-approve", "--no-stream"]
    )

    out = capsys.readouterr().out
    assert exit_code == 0
    assert "assistant> full answer" in out


# ---------------------------------------------------------------------------
# Session-wide budget ceilings
# ---------------------------------------------------------------------------


def test_session_max_turns_refuses_further_turns_once_reached(tmp_path) -> None:
    project = sample_repo(tmp_path)
    client = FakeClient(
        [
            FakeResponse([text_block("one")], "end_turn"),
            FakeResponse([text_block("two")], "end_turn"),
        ]
    )
    session = ChatSession(project, client=client, auto_approve=True, session_max_turns=2)

    state1 = session.send("first")
    state2 = session.send("second")
    # A third send would be an AssertionError from FakeClient if the agent
    # were actually asked to run a turn -- proving this one wasn't.
    state3 = session.send("third")

    assert state1.status is RunStatus.COMPLETE
    assert state2.status is RunStatus.COMPLETE
    assert state3.status is RunStatus.BUDGET_EXCEEDED
    assert state3.final_answer is None
    assert len(client.messages.calls) == 2  # the third truly never called out
    assert session.summary().turns == 2  # the refused attempt doesn't count
    assert session.session_budget_exceeded is not None
    assert "steps" in str(session.session_budget_exceeded)


def test_session_max_cost_refuses_once_reached(tmp_path) -> None:
    project = sample_repo(tmp_path)
    client = FakeClient(
        [
            FakeResponse(
                [text_block("expensive")],
                "end_turn",
                input_tokens=1_000_000,
                output_tokens=1_000_000,
            ),
        ]
    )
    # Opus 5 pricing ($5/1M in + $25/1M out) puts one turn's cost at $30,
    # comfortably over a $1 session ceiling.
    session = ChatSession(project, client=client, auto_approve=True, session_max_cost_usd=1.0)

    state1 = session.send("first")
    state2 = session.send("second")

    assert state1.status is RunStatus.COMPLETE
    assert state2.status is RunStatus.BUDGET_EXCEEDED
    assert len(client.messages.calls) == 1
    assert "cost_usd" in str(session.session_budget_exceeded)


def test_session_budget_exceeded_stays_tripped(tmp_path) -> None:
    """Once reached, a session stays refused rather than being re-checked."""
    project = sample_repo(tmp_path)
    client = FakeClient([FakeResponse([text_block("one")], "end_turn")])
    session = ChatSession(project, client=client, auto_approve=True, session_max_turns=1)

    session.send("first")
    state2 = session.send("second")
    state3 = session.send("third")

    assert state2.status is state3.status is RunStatus.BUDGET_EXCEEDED
    assert len(client.messages.calls) == 1


def test_session_ceilings_disabled_with_none(tmp_path) -> None:
    project = sample_repo(tmp_path)
    client = FakeClient(
        [FakeResponse([text_block(f"turn {i}")], "end_turn") for i in range(5)]
    )
    session = ChatSession(
        project,
        client=client,
        auto_approve=True,
        session_max_cost_usd=None,
        session_max_turns=None,
        session_max_wall_clock_seconds=None,
    )

    for i in range(5):
        state = session.send(f"message {i}")
        assert state.status is RunStatus.COMPLETE

    assert session.session_budget_exceeded is None


# ---------------------------------------------------------------------------
# format_chat_summary
# ---------------------------------------------------------------------------


def test_format_chat_summary_reports_everything() -> None:
    summary = ChatSessionSummary(
        turns=3,
        files_touched=["a.py", "b.py"],
        total_input_tokens=1000,
        total_output_tokens=200,
        total_cost_usd=0.05,
        duration_seconds=12.3,
    )
    rendered = format_chat_summary(summary)
    assert "Turns: 3" in rendered
    assert "a.py" in rendered and "b.py" in rendered
    assert "1000 in / 200 out / 1200 total" in rendered
    assert "$0.0500" in rendered
    assert "12.3s" in rendered
    assert "Budget" not in rendered  # nothing to report when it wasn't hit


def test_format_chat_summary_reports_a_hit_session_budget() -> None:
    summary = ChatSessionSummary(
        turns=2,
        files_touched=[],
        total_input_tokens=10,
        total_output_tokens=10,
        total_cost_usd=1.0,
        duration_seconds=1.0,
        session_budget_exceeded="Budget exceeded: cost_usd reached 1.0 of a 1.0 limit.",
    )
    rendered = format_chat_summary(summary)
    assert "Budget: EXCEEDED" in rendered
    assert "cost_usd reached 1.0" in rendered


# ---------------------------------------------------------------------------
# CLI REPL
# ---------------------------------------------------------------------------


def test_cli_chat_repl_runs_turns_and_prints_summary_on_exit(tmp_path, monkeypatch, capsys) -> None:
    project = sample_repo(tmp_path)
    client = FakeClient(
        [
            FakeResponse([text_block("hi")], "end_turn"),
            FakeResponse([text_block("bye")], "end_turn"),
        ]
    )

    def fake_chat_session(project_root, **kwargs):
        return ChatSession(project_root, client=client, **{k: v for k, v in kwargs.items() if k != "client"})

    monkeypatch.setattr("agentmeshai.cli.ChatSession", fake_chat_session)

    inputs = iter(["hello", "/cost", "goodbye", "/exit"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(inputs))

    exit_code = main(["chat", "--project-root", str(project), "--auto-approve"])

    out = capsys.readouterr().out
    assert exit_code == 0
    assert "assistant> hi" in out
    assert "assistant> bye" in out
    assert "Session summary:" in out
    assert "Turns: 2" in out


def test_cli_confine_command_paths_flag_reaches_chat_session(
    tmp_path, monkeypatch
) -> None:
    project = sample_repo(tmp_path)
    client = FakeClient([])
    captured = {}

    def fake_chat_session(project_root, **kwargs):
        captured.update(kwargs)
        return ChatSession(project_root, client=client, **{k: v for k, v in kwargs.items() if k != "client"})

    monkeypatch.setattr("agentmeshai.cli.ChatSession", fake_chat_session)

    def raise_eof(prompt=""):
        raise EOFError

    monkeypatch.setattr("builtins.input", raise_eof)

    main(["chat", "--project-root", str(project), "--confine-command-paths"])

    assert captured["confine_command_paths"] is True


def test_cli_chat_repl_stops_prompting_once_session_budget_is_exceeded(
    tmp_path, monkeypatch, capsys
) -> None:
    project = sample_repo(tmp_path)
    client = FakeClient([FakeResponse([text_block("hi")], "end_turn")])

    def fake_chat_session(project_root, **kwargs):
        return ChatSession(project_root, client=client, **{k: v for k, v in kwargs.items() if k != "client"})

    monkeypatch.setattr("agentmeshai.cli.ChatSession", fake_chat_session)

    # Three inputs canned, but the loop must stop itself after the second
    # is refused -- if it asked for a third, `next(inputs)` would raise
    # StopIteration and fail the test instead of a clean exit.
    inputs = iter(["hello", "this one should be refused"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(inputs))

    exit_code = main(
        [
            "chat",
            "--project-root",
            str(project),
            "--auto-approve",
            "--session-max-turns",
            "1",
        ]
    )

    out = capsys.readouterr().out
    assert exit_code == 0
    assert "assistant> hi" in out
    assert "[BUDGET_EXCEEDED]" in out
    assert "Session summary:" in out
    assert "Budget: EXCEEDED" in out


def test_cli_chat_repl_exits_gracefully_on_eof(tmp_path, monkeypatch, capsys) -> None:
    project = sample_repo(tmp_path)
    client = FakeClient([])

    def fake_chat_session(project_root, **kwargs):
        return ChatSession(project_root, client=client, **{k: v for k, v in kwargs.items() if k != "client"})

    monkeypatch.setattr("agentmeshai.cli.ChatSession", fake_chat_session)

    def raise_eof(prompt=""):
        raise EOFError

    monkeypatch.setattr("builtins.input", raise_eof)

    exit_code = main(["chat", "--project-root", str(project)])

    out = capsys.readouterr().out
    assert exit_code == 0
    assert "Session summary:" in out
    assert "Turns: 0" in out


# ---------------------------------------------------------------------------
# Bare `compy` defaults to `compy chat`
# ---------------------------------------------------------------------------


def test_bare_compy_with_no_args_defaults_to_chat(tmp_path, monkeypatch, capsys) -> None:
    project = sample_repo(tmp_path)
    client = FakeClient([])

    def fake_chat_session(project_root, **kwargs):
        return ChatSession(project_root, client=client, **{k: v for k, v in kwargs.items() if k != "client"})

    monkeypatch.setattr("agentmeshai.cli.ChatSession", fake_chat_session)
    monkeypatch.chdir(project)

    def raise_eof(prompt=""):
        raise EOFError

    monkeypatch.setattr("builtins.input", raise_eof)

    exit_code = main([])

    out = capsys.readouterr().out
    assert exit_code == 0
    assert "Chat session started." in out


def test_bare_compy_with_only_flags_still_defaults_to_chat(tmp_path, monkeypatch, capsys) -> None:
    project = sample_repo(tmp_path)
    client = FakeClient([])

    def fake_chat_session(project_root, **kwargs):
        assert project_root == str(project)
        return ChatSession(project_root, client=client, **{k: v for k, v in kwargs.items() if k != "client"})

    monkeypatch.setattr("agentmeshai.cli.ChatSession", fake_chat_session)

    def raise_eof(prompt=""):
        raise EOFError

    monkeypatch.setattr("builtins.input", raise_eof)

    exit_code = main(["--project-root", str(project)])

    assert exit_code == 0


def test_compy_do_is_not_redirected_to_chat(monkeypatch) -> None:
    # A real subcommand must never be swallowed by the bare-compy default.
    called = {}

    def fake_run_do(args):
        called["ran"] = True
        return 0

    monkeypatch.setattr("agentmeshai.cli._run_do", fake_run_do)
    exit_code = main(["do", "a task"])

    assert exit_code == 0
    assert called.get("ran") is True


# ---------------------------------------------------------------------------
# `/scan`, `/scan-fix`, `/scan-verify` — the chat-mode slash commands
# ---------------------------------------------------------------------------


def _fake_chat_session_factory(client, monkeypatch):
    def fake_chat_session(project_root, **kwargs):
        return ChatSession(project_root, client=client, **{k: v for k, v in kwargs.items() if k != "client"})

    monkeypatch.setattr("agentmeshai.cli.ChatSession", fake_chat_session)


def test_cli_chat_scan_command_writes_findings_json_at_project_root(
    tmp_path, monkeypatch, capsys
) -> None:
    from agentmeshai.scan_mode import Finding, ScanSummary

    project = sample_repo(tmp_path)
    _fake_chat_session_factory(FakeClient([]), monkeypatch)

    def fake_run_scan(path, **kwargs):
        return ScanSummary(
            status="COMPLETE",
            files_scanned=["a.py"],
            findings=[
                Finding(
                    id="F1", file="a.py", line_range=[1, 2], severity="high",
                    description="Hardcoded key", suggested_fix="use env var",
                )
            ],
            report_text="1 issue found.",
        )

    monkeypatch.setattr("agentmeshai.cli.run_scan", fake_run_scan)
    inputs = iter(["/scan", "/exit"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(inputs))

    exit_code = main(["chat", "--project-root", str(project)])

    assert exit_code == 0
    report_path = project / "findings.json"
    assert report_path.exists()
    written = json.loads(report_path.read_text())
    assert written == [
        {
            "id": "F1", "file": "a.py", "line_range": [1, 2], "severity": "high",
            "description": "Hardcoded key", "suggested_fix": "use env var",
            "status": "open",
        }
    ]
    out = capsys.readouterr().out
    assert "Wrote 1 finding(s) total to" in out


def test_cli_chat_scan_command_merges_into_an_existing_report(
    tmp_path, monkeypatch, capsys
) -> None:
    from agentmeshai.scan_mode import Finding, ScanSummary, findings_to_json

    project = sample_repo(tmp_path)
    existing = [
        Finding(
            id="F1", file="a.py", line_range=[1, 2], severity="high",
            description="Hardcoded key", suggested_fix="use env var", status="fixed",
        )
    ]
    (project / "findings.json").write_text(findings_to_json(existing), encoding="utf-8")
    _fake_chat_session_factory(FakeClient([]), monkeypatch)

    def fake_run_scan(path, **kwargs):
        return ScanSummary(status="COMPLETE", files_scanned=["b.py"], findings=[], report_text="")

    monkeypatch.setattr("agentmeshai.cli.run_scan", fake_run_scan)
    inputs = iter(["/scan", "/exit"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(inputs))

    exit_code = main(["chat", "--project-root", str(project)])

    assert exit_code == 0
    written = json.loads((project / "findings.json").read_text())
    assert len(written) == 1
    assert written[0]["id"] == "F1"
    assert written[0]["status"] == "fixed"  # kept -- not rediscovered, but not dropped either
    out = capsys.readouterr().out
    assert "(1 previously known)" in out


def test_cli_chat_scan_fix_command_marks_status_fixed_on_a_fixed_outcome(
    tmp_path, monkeypatch, capsys
) -> None:
    from agentmeshai.fix_mode import FixResult
    from agentmeshai.scan_mode import Finding, findings_to_json

    project = sample_repo(tmp_path)
    findings = [
        Finding(
            id="F1", file="a.py", line_range=[1, 2], severity="high",
            description="Hardcoded key", suggested_fix="use env var",
        )
    ]
    report_path = project / "findings.json"
    report_path.write_text(findings_to_json(findings), encoding="utf-8")
    _fake_chat_session_factory(FakeClient([]), monkeypatch)

    def fake_fix_finding(finding, project_root, *, approve_fn, **kwargs):
        return FixResult(
            finding_id=finding.id, outcome="fixed", detail="Fixed and tests pass.",
            approved=True, diff="--diff--",
        )

    monkeypatch.setattr("agentmeshai.cli.fix_finding", fake_fix_finding)
    inputs = iter([f"/scan-fix {report_path} F1", "/exit"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(inputs))

    exit_code = main(["chat", "--project-root", str(project)])

    assert exit_code == 0
    written = json.loads(report_path.read_text())
    assert written[0]["status"] == "fixed"
    out = capsys.readouterr().out
    assert "[FIXED] F1: Fixed and tests pass." in out


def test_cli_chat_scan_fix_command_leaves_status_open_on_a_skipped_outcome(
    tmp_path, monkeypatch
) -> None:
    from agentmeshai.fix_mode import FixResult
    from agentmeshai.scan_mode import Finding, findings_to_json

    project = sample_repo(tmp_path)
    findings = [
        Finding(
            id="F1", file="a.py", line_range=[1, 2], severity="high",
            description="Hardcoded key", suggested_fix="use env var",
        )
    ]
    report_path = project / "findings.json"
    report_path.write_text(findings_to_json(findings), encoding="utf-8")
    _fake_chat_session_factory(FakeClient([]), monkeypatch)

    def fake_fix_finding(finding, project_root, *, approve_fn, **kwargs):
        return FixResult(
            finding_id=finding.id, outcome="skipped", detail="Rejected.", approved=False,
        )

    monkeypatch.setattr("agentmeshai.cli.fix_finding", fake_fix_finding)
    inputs = iter([f"/scan-fix {report_path} F1", "/exit"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(inputs))

    exit_code = main(["chat", "--project-root", str(project)])

    assert exit_code == 0
    written = json.loads(report_path.read_text())
    assert written[0]["status"] == "open"  # unchanged -- nothing was actually fixed


def test_cli_chat_scan_fix_command_reports_an_unknown_finding_id(
    tmp_path, monkeypatch, capsys
) -> None:
    from agentmeshai.scan_mode import findings_to_json

    project = sample_repo(tmp_path)
    report_path = project / "findings.json"
    report_path.write_text(findings_to_json([]), encoding="utf-8")
    _fake_chat_session_factory(FakeClient([]), monkeypatch)

    inputs = iter([f"/scan-fix {report_path} F999", "/exit"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(inputs))

    exit_code = main(["chat", "--project-root", str(project)])

    assert exit_code == 0
    out = capsys.readouterr().out
    assert "No finding with id 'F999'" in out


def test_cli_chat_scan_verify_command_marks_fixed_when_resolved(
    tmp_path, monkeypatch, capsys
) -> None:
    from agentmeshai.scan_mode import Finding, findings_to_json

    project = sample_repo(tmp_path)
    findings = [
        Finding(
            id="F1", file="a.py", line_range=[1, 2], severity="high",
            description="Hardcoded key", suggested_fix="use env var",
        )
    ]
    report_path = project / "findings.json"
    report_path.write_text(findings_to_json(findings), encoding="utf-8")
    _fake_chat_session_factory(FakeClient([]), monkeypatch)

    def fake_verify_finding(finding, project_root, **kwargs):
        return False, "Now reads from the environment."

    monkeypatch.setattr("agentmeshai.cli.verify_finding", fake_verify_finding)
    inputs = iter([f"/scan-verify {report_path} F1", "/exit"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(inputs))

    exit_code = main(["chat", "--project-root", str(project)])

    assert exit_code == 0
    written = json.loads(report_path.read_text())
    assert written[0]["status"] == "fixed"
    out = capsys.readouterr().out
    assert "[F1] Resolved: Now reads from the environment." in out


def test_cli_chat_scan_verify_command_leaves_open_when_still_present(
    tmp_path, monkeypatch
) -> None:
    from agentmeshai.scan_mode import Finding, findings_to_json

    project = sample_repo(tmp_path)
    findings = [
        Finding(
            id="F1", file="a.py", line_range=[1, 2], severity="high",
            description="Hardcoded key", suggested_fix="use env var",
        )
    ]
    report_path = project / "findings.json"
    report_path.write_text(findings_to_json(findings), encoding="utf-8")
    _fake_chat_session_factory(FakeClient([]), monkeypatch)

    def fake_verify_finding(finding, project_root, **kwargs):
        return True, "Still hardcoded."

    monkeypatch.setattr("agentmeshai.cli.verify_finding", fake_verify_finding)
    inputs = iter([f"/scan-verify {report_path} F1", "/exit"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(inputs))

    exit_code = main(["chat", "--project-root", str(project)])

    assert exit_code == 0
    written = json.loads(report_path.read_text())
    assert written[0]["status"] == "open"


def test_cli_chat_unknown_slash_command_is_reported_not_sent_to_the_model(
    tmp_path, monkeypatch, capsys
) -> None:
    project = sample_repo(tmp_path)
    _fake_chat_session_factory(FakeClient([]), monkeypatch)  # never called -- proves this

    inputs = iter(["/frobnicate", "/exit"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(inputs))

    exit_code = main(["chat", "--project-root", str(project)])

    assert exit_code == 0
    out = capsys.readouterr().out
    assert "Unknown command: '/frobnicate'" in out


def test_cli_chat_help_command_lists_the_slash_commands(tmp_path, monkeypatch, capsys) -> None:
    project = sample_repo(tmp_path)
    _fake_chat_session_factory(FakeClient([]), monkeypatch)

    inputs = iter(["/help", "/exit"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(inputs))

    exit_code = main(["chat", "--project-root", str(project)])

    assert exit_code == 0
    out = capsys.readouterr().out
    assert "/scan [path]" in out
    assert "/scan-fix <report-path> <finding-id>" in out
    assert "/scan-verify <report-path> <finding-id>" in out


# ---------------------------------------------------------------------------
# Mid-run interruption: the stdin-queue helpers
# ---------------------------------------------------------------------------


def test_make_cancel_check_returns_none_on_an_empty_queue() -> None:
    q: "queue.Queue" = queue.Queue()
    cancel_check = _make_cancel_check(q)

    assert cancel_check() is None


def test_make_cancel_check_returns_a_waiting_line() -> None:
    q: "queue.Queue" = queue.Queue()
    q.put("actually, do something else")
    cancel_check = _make_cancel_check(q)

    assert cancel_check() == "actually, do something else"
    assert q.empty()  # consumed, not left behind


def test_make_cancel_check_puts_eof_back_rather_than_treating_it_as_a_redirect() -> None:
    q: "queue.Queue" = queue.Queue()
    q.put(_STDIN_CLOSED)
    cancel_check = _make_cancel_check(q)

    assert cancel_check() is None  # EOF mid-turn isn't a redirect
    assert q.get_nowait() is _STDIN_CLOSED  # left for the REPL loop's own read


def test_queued_read_line_prints_the_prompt_and_returns_the_queued_line(capsys) -> None:
    q: "queue.Queue" = queue.Queue()
    q.put("y")
    read_line = _queued_read_line(q)

    answer = read_line("Approve? [y/N]: ")

    assert answer == "y"
    assert capsys.readouterr().out == "Approve? [y/N]: "


def test_queued_read_line_raises_eof_on_the_closed_sentinel() -> None:
    q: "queue.Queue" = queue.Queue()
    q.put(_STDIN_CLOSED)
    read_line = _queued_read_line(q)

    with pytest.raises(EOFError):
        read_line("prompt: ")


def test_get_next_line_returns_a_waiting_line() -> None:
    q: "queue.Queue" = queue.Queue()
    q.put("hello")

    assert _get_next_line(q) == "hello"


def test_get_next_line_returns_none_on_eof() -> None:
    q: "queue.Queue" = queue.Queue()
    q.put(_STDIN_CLOSED)

    assert _get_next_line(q) is None


def test_start_stdin_reader_feeds_lines_in_order_then_eof(monkeypatch) -> None:
    inputs = iter(["one", "two"])
    monkeypatch.setattr("builtins.input", lambda: next(inputs))

    q = _start_stdin_reader()

    assert q.get(timeout=2) == "one"
    assert q.get(timeout=2) == "two"
    assert q.get(timeout=2) is _STDIN_CLOSED


# ---------------------------------------------------------------------------
# Mid-run interruption: a real turn, interrupted and redirected
# ---------------------------------------------------------------------------


def test_cli_chat_interrupts_a_running_turn_and_redirects_to_the_new_message(
    tmp_path, monkeypatch, capsys
) -> None:
    project = sample_repo(tmp_path)
    # The first turn's own single step (a tool call, giving a real gap to
    # interrupt inside before its *second* step would otherwise ask the
    # model for a final answer) -- the interrupt lands after this step
    # completes but before that second call ever happens, so the next
    # response FakeClient serves is the *redirected* turn's own answer,
    # not a second response for the abandoned turn.
    client = FakeClient(
        [
            FakeResponse([tool_use_block("tu_1", "read_file", {"path": "notes.txt"})], "tool_use"),
            FakeResponse([text_block("redirected answer")], "end_turn"),
        ]
    )

    def fake_chat_session(project_root, **kwargs):
        return ChatSession(project_root, client=client, **{k: v for k, v in kwargs.items() if k != "client"})

    monkeypatch.setattr("agentmeshai.cli.ChatSession", fake_chat_session)

    calls = {"count": 0}

    def fake_input(prompt: str = "") -> str:
        calls["count"] += 1
        if calls["count"] == 1:
            return "look at notes.txt"
        if calls["count"] == 2:
            # A real terminal can't produce this before the first turn's
            # own first step has actually run -- this sleep stands in for
            # that real-world separation so the interrupt lands where the
            # test intends (mid-turn, after the read_file step) rather
            # than racing ahead of it.
            time.sleep(0.1)
            return "never mind, do something else"
        if calls["count"] == 3:
            return "/exit"
        # The reader thread's loop calls input() again immediately after
        # "/exit" -- this must actually end it (EOFError), or it spins
        # in a tight, non-blocking loop forever, starving the main
        # thread of the GIL long after this test itself is done with it.
        raise EOFError

    monkeypatch.setattr("builtins.input", fake_input)

    exit_code = main(["chat", "--project-root", str(project), "--auto-approve"])

    out = capsys.readouterr().out
    assert exit_code == 0
    assert "[Interrupted" in out
    assert "assistant> redirected answer" in out


# ---------------------------------------------------------------------------
# Project memory (COMPY.md) / `/remember`
# ---------------------------------------------------------------------------


def test_chat_session_injects_compy_md_into_the_system_prompt(tmp_path) -> None:
    project = sample_repo(tmp_path)
    (project / "COMPY.md").write_text("Always use type hints in this project.")
    client = FakeClient([FakeResponse([text_block("ok")], "end_turn")])
    session = ChatSession(project, client=client)

    session.send("hi")

    system_prompt = client.messages.calls[0]["system"]
    assert "Always use type hints in this project." in system_prompt
    assert "Project memory (COMPY.md)" in system_prompt


def test_chat_session_remember_writes_compy_md_and_updates_the_live_prompt(tmp_path) -> None:
    project = sample_repo(tmp_path)
    client = FakeClient(
        [FakeResponse([text_block("first")], "end_turn"), FakeResponse([text_block("second")], "end_turn")]
    )
    session = ChatSession(project, client=client)

    session.send("hi")
    assert "Project memory" not in client.messages.calls[0]["system"]

    path = session.remember("Build with `make build`, not raw setup.py.")
    assert path == project / "COMPY.md"
    assert "Build with `make build`, not raw setup.py." in path.read_text()

    session.send("hi again")
    assert "Build with `make build`, not raw setup.py." in client.messages.calls[1]["system"]


def test_cli_chat_remember_command_appends_a_note(tmp_path, monkeypatch, capsys) -> None:
    project = sample_repo(tmp_path)
    _fake_chat_session_factory(FakeClient([]), monkeypatch)
    inputs = iter(["/remember Run integration tests with --slow.", "/exit"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(inputs))

    exit_code = main(["chat", "--project-root", str(project)])

    assert exit_code == 0
    content = (project / "COMPY.md").read_text()
    assert "Run integration tests with --slow." in content
    out = capsys.readouterr().out
    assert "Remembered in" in out


def test_cli_chat_remember_with_no_note_shows_usage(tmp_path, monkeypatch, capsys) -> None:
    project = sample_repo(tmp_path)
    _fake_chat_session_factory(FakeClient([]), monkeypatch)
    inputs = iter(["/remember", "/exit"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(inputs))

    exit_code = main(["chat", "--project-root", str(project)])

    assert exit_code == 0
    assert not (project / "COMPY.md").exists()
    out = capsys.readouterr().out
    assert "Usage: /remember" in out
