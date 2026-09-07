"""Integration tests for chat mode (Step 7): `ChatSession` and the
`compy chat` REPL.

The build sequence's own spec: simulate a short multi-turn session (2-3
user inputs) and confirm context/history persists correctly across
turns. No real API call — a fake client cans each turn, and approval
decisions are plain callbacks rather than real stdin.
"""

from __future__ import annotations

import json

from agentmeshai.chat_mode import ChatSession, ChatSessionSummary
from agentmeshai.cli import format_chat_summary, main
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
