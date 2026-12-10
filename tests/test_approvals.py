"""Tests for the pause/resume approval boundary.

These deliberately exercise the boundary itself: that a gated tool does not
execute before approval, that the conversation is rebuilt correctly on the
far side of the pause, and that a denial reaches the model as something it
can act on rather than ending the run.
"""

import pytest

from agentmeshai.agent import Agent
from agentmeshai.event_log import EventLog
from agentmeshai.guardrails import ApprovalManager, PendingApproval
from agentmeshai.models import EventType, RunStatus, ToolSchema
from agentmeshai.registry import ToolRegistry
from tests.test_agent import (
    FakeClient,
    FakeResponse,
    make_config,
    text_block,
    tool_use_block,
)


def event_types(state) -> list[EventType]:
    return [event.type for event in state.events]


def make_approval_registry(calls=None) -> ToolRegistry:
    """A registry whose gated tool actually works once approved.

    Distinct from test_agent's registry, where send_email asserts if it is
    ever called — right for proving the gate holds, wrong here, where the
    whole point is that approval lets the call through.
    """
    registry = ToolRegistry()

    def record(name, value):
        if calls is not None:
            calls.append((name, value))

    def search_web(query: str) -> dict:
        record("search_web", query)
        return {"query": query, "hits": ["result one"]}

    def send_email(to: str) -> str:
        record("send_email", to)
        return f"sent to {to}"

    registry.register(
        ToolSchema(
            name="search_web",
            description="Search the web.",
            params={"query": {"type": "string"}},
            required=["query"],
        ),
        search_web,
    )
    registry.register(
        ToolSchema(
            name="send_email",
            description="Send an email.",
            params={"to": {"type": "string"}},
            required=["to"],
        ),
        send_email,
    )
    return registry


def gated_agent(client, calls=None, *, manager=None, **kwargs):
    """An agent whose send_email tool is gated behind approval."""
    return Agent(
        make_config(requires_approval_for=["send_email"]),
        make_approval_registry(calls),
        client=client,
        approval_manager=manager,
        sleep_fn=lambda _: None,
        **kwargs,
    )


def pause_on_email(calls=None, manager=None, *, tail=()):
    """Run an agent until it pauses on send_email; return (agent, state)."""
    client = FakeClient(
        [
            FakeResponse(
                [tool_use_block("tu_1", "send_email", {"to": "a@example.com"})],
                "tool_use",
            ),
            *tail,
        ]
    )
    agent = gated_agent(client, calls, manager=manager)
    state = agent.run("email the team", run_id="run-1")
    return agent, state


# ---------------------------------------------------------------------------
# The pause
# ---------------------------------------------------------------------------


def test_run_pauses_at_an_approval_required_call() -> None:
    calls: list = []
    _, state = pause_on_email(calls)

    assert state.status is RunStatus.WAITING_APPROVAL
    assert calls == []  # the gated tool did not run
    assert state.final_answer is None
    assert state.events[-1].type is EventType.APPROVAL_REQUESTED


def test_pause_records_the_call_that_needs_approval() -> None:
    _, state = pause_on_email()
    approval = state.events[-1]

    assert approval.payload["tool_name"] == "send_email"
    assert approval.payload["params"] == {"to": "a@example.com"}
    # The approval points back at the TOOL_CALL that triggered it.
    parent = {event.id: event for event in state.events}[approval.parent_event_id]
    assert parent.type is EventType.TOOL_CALL
    assert parent.payload["tool_use_id"] == "tu_1"


def test_pause_enqueues_a_pending_approval() -> None:
    manager = ApprovalManager()
    _, state = pause_on_email(manager=manager)

    pending = manager.list_pending()
    assert len(pending) == 1
    assert pending[0].run_id == "run-1"
    assert pending[0].tool_name == "send_email"
    assert pending[0].params == {"to": "a@example.com"}
    assert pending[0].event_id == state.events[-1].id
    assert pending[0].is_pending


def test_pause_works_without_a_manager() -> None:
    _, state = pause_on_email(manager=None)

    assert state.status is RunStatus.WAITING_APPROVAL


# ---------------------------------------------------------------------------
# resume(approved=True)
# ---------------------------------------------------------------------------


def test_resume_approved_executes_the_tool_and_completes() -> None:
    calls: list = []
    manager = ApprovalManager()
    agent, paused = pause_on_email(calls, manager)
    assert calls == []

    agent.client.messages._responses.append(
        FakeResponse([text_block("Email sent.")], "end_turn")
    )
    resumed = agent.resume(paused, approved=True, resolver_note="looks fine")

    assert resumed.status is RunStatus.COMPLETE
    assert resumed.final_answer == "Email sent."
    # The gated tool ran exactly once, and only after approval.
    assert calls == [("send_email", "a@example.com")]


def test_resume_approved_logs_the_grant_and_the_result() -> None:
    manager = ApprovalManager()
    agent, paused = pause_on_email(None, manager)
    agent.client.messages._responses.append(
        FakeResponse([text_block("Email sent.")], "end_turn")
    )

    resumed = agent.resume(paused, approved=True, resolver_note="ok")
    new_events = resumed.events[len(paused.events) :]
    types = [event.type for event in new_events]

    assert EventType.APPROVAL_GRANTED in types
    assert EventType.TOOL_RESULT in types
    assert types[-1] is EventType.AGENT_COMPLETE
    assert EventType.APPROVAL_DENIED not in types

    grant = next(e for e in new_events if e.type is EventType.APPROVAL_GRANTED)
    assert grant.payload["approved"] is True
    assert grant.payload["resolver_note"] == "ok"
    assert grant.payload["tool_name"] == "send_email"


def test_resume_continues_the_conversation_it_paused_in() -> None:
    """The rebuilt history must carry the assistant turn and the tool result."""
    manager = ApprovalManager()
    agent, paused = pause_on_email(None, manager)
    agent.client.messages._responses.append(
        FakeResponse([text_block("Email sent.")], "end_turn")
    )

    agent.resume(paused, approved=True)
    resumed_request = agent.client.messages.calls[-1]["messages"]

    assert resumed_request[0] == {"role": "user", "content": "email the team"}
    assert resumed_request[1]["role"] == "assistant"
    assert resumed_request[1]["content"][0]["name"] == "send_email"
    tool_result = resumed_request[2]["content"][0]
    assert resumed_request[2]["role"] == "user"
    assert tool_result["tool_use_id"] == "tu_1"
    assert tool_result["is_error"] is False


def test_resume_marks_the_request_resolved() -> None:
    manager = ApprovalManager()
    agent, paused = pause_on_email(None, manager)
    agent.client.messages._responses.append(
        FakeResponse([text_block("done")], "end_turn")
    )

    agent.resume(paused, approved=True, resolver_note="fine")

    assert manager.list_pending() == []
    request = manager.get("run-1", paused.events[-1].id)
    assert request.approved is True
    assert request.resolver_note == "fine"
    assert request.resolved_at is not None


def test_resume_preserves_run_id_and_event_history() -> None:
    manager = ApprovalManager()
    agent, paused = pause_on_email(None, manager)
    agent.client.messages._responses.append(
        FakeResponse([text_block("done")], "end_turn")
    )

    resumed = agent.resume(paused, approved=True)

    assert resumed.run_id == paused.run_id == "run-1"
    # The resumed state carries the whole run, not just the new part.
    assert len(resumed.events) > len(paused.events)
    assert event_types(resumed)[: len(paused.events)] == event_types(paused)
    assert [event.seq for event in resumed.events] == list(
        range(len(resumed.events))
    )


# ---------------------------------------------------------------------------
# resume(approved=False)
# ---------------------------------------------------------------------------


def test_resume_denied_does_not_execute_the_tool() -> None:
    calls: list = []
    manager = ApprovalManager()
    agent, paused = pause_on_email(calls, manager)
    agent.client.messages._responses.append(
        FakeResponse([text_block("I could not send the email.")], "end_turn")
    )

    resumed = agent.resume(paused, approved=False, resolver_note="not authorized")

    assert calls == []  # never executed, before or after the decision
    assert resumed.status is RunStatus.COMPLETE
    assert resumed.final_answer == "I could not send the email."


def test_resume_denied_feeds_the_denial_back_to_the_model() -> None:
    manager = ApprovalManager()
    agent, paused = pause_on_email(None, manager)
    agent.client.messages._responses.append(
        FakeResponse([text_block("Understood.")], "end_turn")
    )

    agent.resume(paused, approved=False, resolver_note="not authorized")
    tool_result = agent.client.messages.calls[-1]["messages"][2]["content"][0]

    assert tool_result["type"] == "tool_result"
    assert tool_result["tool_use_id"] == "tu_1"
    assert tool_result["is_error"] is True
    assert "denied" in tool_result["content"]
    assert "not authorized" in tool_result["content"]


def test_resume_denied_logs_the_denial() -> None:
    manager = ApprovalManager()
    agent, paused = pause_on_email(None, manager)
    agent.client.messages._responses.append(
        FakeResponse([text_block("Understood.")], "end_turn")
    )

    resumed = agent.resume(paused, approved=False, resolver_note="nope")
    new_events = resumed.events[len(paused.events) :]

    denial = next(e for e in new_events if e.type is EventType.APPROVAL_DENIED)
    assert denial.payload["approved"] is False
    assert denial.payload["resolver_note"] == "nope"
    assert EventType.APPROVAL_GRANTED not in [e.type for e in new_events]


def test_denied_run_continues_rather_than_dying() -> None:
    """The model gets another turn — the denial is not the end of the run."""
    manager = ApprovalManager()
    agent, paused = pause_on_email(None, manager)
    calls_before = len(agent.client.messages.calls)
    agent.client.messages._responses.append(
        FakeResponse([text_block("I will summarize instead.")], "end_turn")
    )

    resumed = agent.resume(paused, approved=False)

    assert len(agent.client.messages.calls) == calls_before + 1
    assert resumed.status is RunStatus.COMPLETE
    assert resumed.final_answer == "I will summarize instead."


def test_model_can_adapt_by_using_a_different_tool_after_denial() -> None:
    calls: list = []
    manager = ApprovalManager()
    agent, paused = pause_on_email(calls, manager)
    # After the denial the model routes around it via an ungated tool.
    agent.client.messages._responses.extend(
        [
            FakeResponse(
                [tool_use_block("tu_2", "search_web", {"query": "contacts"})],
                "tool_use",
            ),
            FakeResponse([text_block("Found an alternative.")], "end_turn"),
        ]
    )

    resumed = agent.resume(paused, approved=False, resolver_note="denied")

    assert resumed.status is RunStatus.COMPLETE
    assert resumed.final_answer == "Found an alternative."
    assert calls == [("search_web", "contacts")]  # send_email never ran


def test_denied_run_can_still_fail_gracefully() -> None:
    """A model that gives up produces a clean COMPLETE, not a crash."""
    manager = ApprovalManager()
    agent, paused = pause_on_email(None, manager)
    agent.client.messages._responses.append(
        FakeResponse(
            [text_block("I cannot proceed without sending the email.")],
            "end_turn",
        )
    )

    resumed = agent.resume(paused, approved=False)

    assert resumed.status is RunStatus.COMPLETE
    assert "cannot proceed" in resumed.final_answer


# ---------------------------------------------------------------------------
# Resume guards
# ---------------------------------------------------------------------------


def test_resume_rejects_a_run_that_is_not_waiting() -> None:
    client = FakeClient([FakeResponse([text_block("done")], "end_turn")])
    agent = gated_agent(client)
    state = agent.run("goal")
    assert state.status is RunStatus.COMPLETE

    with pytest.raises(ValueError, match="WAITING_APPROVAL"):
        agent.resume(state, approved=True)


def test_resume_twice_is_refused_by_the_manager() -> None:
    manager = ApprovalManager()
    agent, paused = pause_on_email(None, manager)
    agent.client.messages._responses.append(
        FakeResponse([text_block("done")], "end_turn")
    )
    agent.resume(paused, approved=True)

    with pytest.raises(ValueError, match="already resolved"):
        manager.resolve("run-1", paused.events[-1].id, approved=False)


def test_resume_pauses_again_on_a_second_gated_call() -> None:
    """One approval unblocks one call, not the gate itself."""
    calls: list = []
    manager = ApprovalManager()
    agent, paused = pause_on_email(calls, manager)
    agent.client.messages._responses.append(
        FakeResponse(
            [tool_use_block("tu_2", "send_email", {"to": "b@example.com"})],
            "tool_use",
        )
    )

    resumed = agent.resume(paused, approved=True)

    assert resumed.status is RunStatus.WAITING_APPROVAL
    assert calls == [("send_email", "a@example.com")]  # only the approved one
    assert len(manager.list_pending()) == 1
    assert manager.list_pending()[0].params == {"to": "b@example.com"}


def test_resume_from_a_reloaded_run(tmp_path) -> None:
    """A pause survives a round trip through disk — no in-memory state."""
    path = tmp_path / "run.jsonl"
    manager = ApprovalManager()
    client = FakeClient(
        [
            FakeResponse(
                [tool_use_block("tu_1", "send_email", {"to": "a@example.com"})],
                "tool_use",
            ),
            FakeResponse([text_block("Email sent.")], "end_turn"),
        ]
    )
    agent = gated_agent(client, manager=manager, event_log_path=path)
    paused = agent.run("email the team", run_id="run-1")

    # Rebuild the paused state from the recording alone.
    reloaded = EventLog.from_jsonl(path)
    paused.events = reloaded.get_events()

    resumed = agent.resume(paused, approved=True)

    assert resumed.status is RunStatus.COMPLETE
    assert resumed.final_answer == "Email sent."


# ---------------------------------------------------------------------------
# Mixed turns: a gated call alongside ungated ones
# ---------------------------------------------------------------------------


def test_ungated_calls_before_the_gate_are_preserved_across_the_pause() -> None:
    """Work already done before the pause must not be redone or lost."""
    calls: list = []
    manager = ApprovalManager()
    client = FakeClient(
        [
            FakeResponse(
                [
                    tool_use_block("tu_1", "search_web", {"query": "agents"}),
                    tool_use_block("tu_2", "send_email", {"to": "a@example.com"}),
                ],
                "tool_use",
            ),
            FakeResponse([text_block("All done.")], "end_turn"),
        ]
    )
    agent = gated_agent(client, calls, manager=manager)
    paused = agent.run("research then email", run_id="run-1")

    assert paused.status is RunStatus.WAITING_APPROVAL
    assert calls == [("search_web", "agents")]  # ran before the gate

    resumed = agent.resume(paused, approved=True)

    assert resumed.status is RunStatus.COMPLETE
    assert calls == [("search_web", "agents"), ("send_email", "a@example.com")]

    # Both tool results are in the message the model receives, in order.
    results = agent.client.messages.calls[-1]["messages"][2]["content"]
    assert [block["tool_use_id"] for block in results] == ["tu_1", "tu_2"]


def test_ungated_calls_after_the_gate_run_on_resume() -> None:
    calls: list = []
    manager = ApprovalManager()
    client = FakeClient(
        [
            FakeResponse(
                [
                    tool_use_block("tu_1", "send_email", {"to": "a@example.com"}),
                    tool_use_block("tu_2", "search_web", {"query": "after"}),
                ],
                "tool_use",
            ),
            FakeResponse([text_block("All done.")], "end_turn"),
        ]
    )
    agent = gated_agent(client, calls, manager=manager)
    paused = agent.run("email then research", run_id="run-1")

    assert paused.status is RunStatus.WAITING_APPROVAL
    assert calls == []  # the gate stopped the turn before anything ran

    resumed = agent.resume(paused, approved=True)

    assert resumed.status is RunStatus.COMPLETE
    assert calls == [("send_email", "a@example.com"), ("search_web", "after")]
    results = agent.client.messages.calls[-1]["messages"][2]["content"]
    assert [block["tool_use_id"] for block in results] == ["tu_1", "tu_2"]


# ---------------------------------------------------------------------------
# ApprovalManager
# ---------------------------------------------------------------------------


def test_manager_starts_empty() -> None:
    manager = ApprovalManager()

    assert manager.list_pending() == []
    assert len(manager) == 0


def test_request_returns_a_pending_record() -> None:
    manager = ApprovalManager()
    request = manager.request("run-1", "evt-1", "send_email", {"to": "a"})

    assert isinstance(request, PendingApproval)
    assert request.is_pending
    assert request.approved is None
    assert manager.get("run-1", "evt-1") is request


def test_list_pending_spans_multiple_runs() -> None:
    manager = ApprovalManager()
    manager.request("run-1", "evt-1", "send_email", {"to": "a"})
    manager.request("run-2", "evt-2", "delete_file", {"path": "/tmp/x"})
    manager.request("run-3", "evt-3", "send_email", {"to": "c"})

    pending = manager.list_pending()

    assert len(pending) == 3
    assert {request.run_id for request in pending} == {"run-1", "run-2", "run-3"}


def test_list_pending_filters_by_run() -> None:
    manager = ApprovalManager()
    manager.request("run-1", "evt-1", "send_email", {"to": "a"})
    manager.request("run-1", "evt-2", "send_email", {"to": "b"})
    manager.request("run-2", "evt-3", "delete_file", {"path": "/x"})

    assert len(manager.list_pending("run-1")) == 2
    assert len(manager.list_pending("run-2")) == 1
    assert manager.list_pending("run-missing") == []


def test_resolving_one_run_leaves_the_others_pending() -> None:
    manager = ApprovalManager()
    manager.request("run-1", "evt-1", "send_email", {"to": "a"})
    manager.request("run-2", "evt-2", "delete_file", {"path": "/x"})
    manager.request("run-3", "evt-3", "send_email", {"to": "c"})

    manager.resolve("run-2", "evt-2", approved=False, resolver_note="too risky")

    still_pending = manager.list_pending()
    assert {request.run_id for request in still_pending} == {"run-1", "run-3"}
    assert manager.get("run-2", "evt-2").approved is False
    assert len(manager) == 3  # resolved requests are retained for audit


def test_resolve_logs_the_decision_to_a_given_log() -> None:
    manager = ApprovalManager()
    manager.request("run-1", "evt-1", "send_email", {"to": "a"}, agent_name="bot")
    log = EventLog(run_id="run-1")

    event = manager.resolve("run-1", "evt-1", approved=True, log=log)

    assert event.type is EventType.APPROVAL_GRANTED
    assert event.agent_name == "bot"
    assert event.parent_event_id == "evt-1"
    assert log.get_events() == [event]


def test_resolve_uses_the_managers_own_log_when_given_one() -> None:
    log = EventLog(run_id="run-1")
    manager = ApprovalManager(log=log)
    manager.request("run-1", "evt-1", "send_email", {"to": "a"})

    manager.resolve("run-1", "evt-1", approved=False)

    assert len(log) == 1
    assert log.get_events()[0].type is EventType.APPROVAL_DENIED


def test_resolve_without_a_log_still_returns_the_event() -> None:
    manager = ApprovalManager()
    manager.request("run-1", "evt-1", "send_email", {"to": "a"})

    event = manager.resolve("run-1", "evt-1", approved=True)

    assert event.type is EventType.APPROVAL_GRANTED


def test_resolve_unknown_request_raises() -> None:
    with pytest.raises(KeyError):
        ApprovalManager().resolve("run-x", "evt-x", approved=True)


def test_resolve_twice_raises() -> None:
    manager = ApprovalManager()
    manager.request("run-1", "evt-1", "send_email", {"to": "a"})
    manager.resolve("run-1", "evt-1", approved=True)

    with pytest.raises(ValueError, match="already resolved"):
        manager.resolve("run-1", "evt-1", approved=True)


def test_pending_params_are_copied_not_aliased() -> None:
    manager = ApprovalManager()
    params = {"to": "a@example.com"}
    request = manager.request("run-1", "evt-1", "send_email", params)

    params["to"] = "attacker@example.com"

    assert request.params == {"to": "a@example.com"}


# ---------------------------------------------------------------------------
# Regression: a denial must be recoverable from the log
# ---------------------------------------------------------------------------


def test_denial_is_logged_as_a_tool_result() -> None:
    """Without this event, reconstruction cannot rebuild the denied call."""
    manager = ApprovalManager()
    agent, paused = pause_on_email(None, manager)
    agent.client.messages._responses.append(
        FakeResponse([text_block("ok")], "end_turn")
    )

    resumed = agent.resume(paused, approved=False, resolver_note="no")
    new_events = resumed.events[len(paused.events) :]

    result_event = next(
        e for e in new_events if e.type is EventType.TOOL_RESULT
    )
    assert result_event.payload["tool_use_id"] == "tu_1"
    assert result_event.payload["response"]["result"] is None
    assert "denied" in result_event.payload["response"]["error"]


def test_deny_then_pause_again_then_resume_keeps_every_tool_result() -> None:
    """Two gated calls, deny the first: the second pause must still rebuild
    a conversation where every tool_use has a matching tool_result.

    The Anthropic API rejects a request with an unanswered tool_use, so a
    lost denial result is a runtime failure, not a cosmetic gap.
    """
    manager = ApprovalManager()
    calls: list = []
    client = FakeClient(
        [
            FakeResponse(
                [
                    tool_use_block("tu_1", "send_email", {"to": "a@example.com"}),
                    tool_use_block("tu_2", "send_email", {"to": "b@example.com"}),
                ],
                "tool_use",
            ),
            FakeResponse([text_block("Done.")], "end_turn"),
        ]
    )
    agent = gated_agent(client, calls, manager=manager)

    first_pause = agent.run("email both", run_id="run-1")
    assert first_pause.status is RunStatus.WAITING_APPROVAL

    second_pause = agent.resume(first_pause, approved=False, resolver_note="no")
    assert second_pause.status is RunStatus.WAITING_APPROVAL

    final = agent.resume(second_pause, approved=True)
    assert final.status is RunStatus.COMPLETE

    request = agent.client.messages.calls[-1]["messages"]
    tool_uses = [
        block["id"] for block in request[1]["content"] if block["type"] == "tool_use"
    ]
    tool_results = [block["tool_use_id"] for block in request[2]["content"]]

    assert tool_uses == ["tu_1", "tu_2"]
    assert tool_results == ["tu_1", "tu_2"]  # the denied one is present
    assert request[2]["content"][0]["is_error"] is True  # tu_1 was denied
    assert calls == [("send_email", "b@example.com")]  # only tu_2 ran


# ---------------------------------------------------------------------------
# ApprovalManager: SQLite persistence
# ---------------------------------------------------------------------------


def test_without_db_path_nothing_survives_a_new_manager_instance(tmp_path) -> None:
    """The default (no db_path) is exactly the old, in-memory-only behavior."""
    first = ApprovalManager()
    first.request("run-1", "evt-1", "send_email", {"to": "a"})

    second = ApprovalManager()  # a fresh, unrelated manager

    assert second.list_pending() == []


def test_pending_request_survives_a_new_manager_on_the_same_db(tmp_path) -> None:
    db_path = tmp_path / "approvals.sqlite3"
    first = ApprovalManager(db_path=db_path)
    first.request("run-1", "evt-1", "send_email", {"to": "a@example.com"}, agent_name="bot")
    first.close()

    second = ApprovalManager(db_path=db_path)  # a fresh instance, same file

    pending = second.get("run-1", "evt-1")
    assert pending is not None
    assert pending.is_pending
    assert pending.tool_name == "send_email"
    assert pending.params == {"to": "a@example.com"}
    assert pending.agent_name == "bot"
    assert second.list_pending() == [pending]


def test_resolved_decision_survives_a_new_manager_on_the_same_db(tmp_path) -> None:
    db_path = tmp_path / "approvals.sqlite3"
    first = ApprovalManager(db_path=db_path)
    first.request("run-1", "evt-1", "send_email", {"to": "a"})
    first.resolve("run-1", "evt-1", approved=True, resolver_note="looks fine")
    first.close()

    second = ApprovalManager(db_path=db_path)

    request = second.get("run-1", "evt-1")
    assert request.approved is True
    assert request.resolver_note == "looks fine"
    assert request.resolved_at is not None
    assert second.list_pending() == []  # already resolved, not still pending


def test_a_second_process_can_resolve_what_the_first_requested(tmp_path) -> None:
    """The scenario db_path exists for: a restart, or a separate resolver."""
    db_path = tmp_path / "approvals.sqlite3"
    requester = ApprovalManager(db_path=db_path)
    requester.request("run-1", "evt-1", "delete_file", {"path": "/tmp/x"})
    requester.close()

    resolver = ApprovalManager(db_path=db_path)
    event = resolver.resolve("run-1", "evt-1", approved=False, resolver_note="too risky")
    resolver.close()

    assert event.type is EventType.APPROVAL_DENIED

    reloaded = ApprovalManager(db_path=db_path)
    assert reloaded.get("run-1", "evt-1").approved is False
    assert reloaded.get("run-1", "evt-1").resolver_note == "too risky"


def test_db_path_creates_missing_parent_directories(tmp_path) -> None:
    db_path = tmp_path / "nested" / "dir" / "approvals.sqlite3"

    manager = ApprovalManager(db_path=db_path)
    manager.request("run-1", "evt-1", "send_email", {"to": "a"})

    assert db_path.exists()


def test_close_is_a_no_op_without_db_path() -> None:
    ApprovalManager().close()  # must not raise
    ApprovalManager().close()  # calling it twice must not raise either


def test_close_is_idempotent_with_db_path(tmp_path) -> None:
    manager = ApprovalManager(db_path=tmp_path / "approvals.sqlite3")
    manager.close()
    manager.close()  # must not raise
