"""Tests for `Agent.run_turn`/`resume_turn`'s `cancel_check` — mid-turn
interruption for a persistent session (chat mode). No real API call:
FakeClient/FakeResponse throughout.

`cancel_check` is consulted once per iteration of the turn's own loop,
before the next model call — never mid-flight of a tool call already in
progress. These tests drive it with a plain closure that returns a
pending message after a chosen number of calls, simulating "the user
typed something while step N was running."
"""

from __future__ import annotations

from typing import Optional

from agentmeshai.agent import Agent
from agentmeshai.models import EventType, RunStatus
from tests.test_agent import FakeClient, FakeResponse, make_config, make_registry, text_block, tool_use_block


def _cancel_after(n: int):
    """A `cancel_check` that returns a pending message starting on its
    ``n``-th call (1-indexed), `None` before that."""
    calls = {"count": 0}

    def check() -> Optional[str]:
        calls["count"] += 1
        if calls["count"] >= n:
            return "actually, stop and do something else"
        return None

    return check


def test_run_turn_stops_early_when_cancel_check_fires() -> None:
    client = FakeClient(
        [
            FakeResponse(
                [tool_use_block("tu_1", "search_web", {"query": "one"})], "tool_use"
            ),
            FakeResponse(
                [tool_use_block("tu_2", "search_web", {"query": "two"})], "tool_use"
            ),
            FakeResponse([text_block("done")], "end_turn"),
        ]
    )
    calls: list = []
    agent = Agent(make_config(), make_registry(calls), client=client)
    messages: list = []

    state = agent.run_turn(
        messages, "find things", cancel_check=_cancel_after(2)
    )

    assert state.status is RunStatus.INTERRUPTED
    assert state.pending_message == "actually, stop and do something else"
    # The first tool call (already in flight when the check first passed)
    # ran to completion -- cancellation only ever blocks the *next* step.
    assert calls == [("search_web", "one")]
    # Only one model call happened -- the second tool_use response was
    # never even requested, since cancel_check fired before it.
    assert len(client.messages.calls) == 1


def test_run_turn_never_interrupts_without_a_cancel_check() -> None:
    client = FakeClient([FakeResponse([text_block("hi")], "end_turn")])
    agent = Agent(make_config(), make_registry(), client=client)
    messages: list = []

    state = agent.run_turn(messages, "hello")

    assert state.status is RunStatus.COMPLETE
    assert state.pending_message is None


def test_interrupted_run_logs_an_interrupted_event() -> None:
    client = FakeClient([FakeResponse([text_block("hi")], "end_turn")])
    agent = Agent(make_config(), make_registry(), client=client)
    messages: list = []

    state = agent.run_turn(messages, "hello", cancel_check=_cancel_after(1))

    assert state.status is RunStatus.INTERRUPTED
    interrupted_events = [e for e in state.events if e.type is EventType.INTERRUPTED]
    assert len(interrupted_events) == 1
    assert interrupted_events[0].payload["pending_message"] == (
        "actually, stop and do something else"
    )
    # Nothing else claims this run completed or failed.
    assert not any(e.type is EventType.AGENT_COMPLETE for e in state.events)


def test_interrupted_turns_messages_reflect_only_completed_work() -> None:
    """The mutated `messages` list a caller holds after an interruption
    contains exactly the completed exchange (the goal, the assistant's
    tool_use, and that tool's real result) -- nothing for the step that
    never ran."""
    client = FakeClient(
        [
            FakeResponse(
                [tool_use_block("tu_1", "search_web", {"query": "one"})], "tool_use"
            ),
        ]
    )
    agent = Agent(make_config(), make_registry(), client=client)
    messages: list = []

    state = agent.run_turn(messages, "find things", cancel_check=_cancel_after(2))

    assert state.status is RunStatus.INTERRUPTED
    assert messages[0] == {"role": "user", "content": "find things"}
    assert messages[1]["role"] == "assistant"
    assert messages[2]["role"] == "user"  # the tool_result turn
    assert messages[2]["content"][0]["tool_use_id"] == "tu_1"
    assert len(messages) == 3  # nothing for the step cancel_check blocked


def test_resume_turn_also_honors_cancel_check_after_the_gate() -> None:
    """A turn that pauses for approval, gets approved, then keeps going
    can still be interrupted on a later step of that same resumption."""
    client = FakeClient(
        [
            FakeResponse(
                [tool_use_block("tu_1", "send_email", {"to": "a@example.com"})],
                "tool_use",
            ),
            FakeResponse(
                [tool_use_block("tu_2", "search_web", {"query": "after"})],
                "tool_use",
            ),
            FakeResponse([text_block("done")], "end_turn"),
        ]
    )
    agent = Agent(
        make_config(requires_approval_for=["send_email"]),
        make_registry(),
        client=client,
    )
    messages: list = []

    state = agent.run_turn(messages, "send it")
    assert state.status is RunStatus.WAITING_APPROVAL

    resumed = agent.resume_turn(
        messages, state, approved=True, cancel_check=_cancel_after(1)
    )

    assert resumed.status is RunStatus.INTERRUPTED
    assert resumed.pending_message == "actually, stop and do something else"
