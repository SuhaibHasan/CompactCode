"""Tests for the agent loop, using a mocked Anthropic client.

No test here touches the network: every model response is canned, and the
fake client asserts if the loop asks for more responses than were provided.
"""

import json
from typing import Any, Optional

import pytest

import anthropic
import httpx2

from agentmeshai.agent import Agent, DEFAULT_MAX_ITERATIONS
from agentmeshai.event_log import (
    EventLog,
    ReplayDivergenceError,
    ReplayMismatchError,
)
from agentmeshai.guardrails import BudgetGuard, BudgetExceededError
from agentmeshai.models import AgentConfig, EventType, RunStatus, ToolSchema
from agentmeshai.registry import ToolRegistry
from tests.request_validation import validate_request


# ---------------------------------------------------------------------------
# Fake Anthropic client
# ---------------------------------------------------------------------------


class FakeBlock:
    """A content block shaped like the SDK's."""

    def __init__(self, **fields: Any) -> None:
        self.__dict__.update(fields)


def text_block(text: str) -> FakeBlock:
    return FakeBlock(type="text", text=text)


def tool_use_block(tool_id: str, name: str, params: dict) -> FakeBlock:
    return FakeBlock(type="tool_use", id=tool_id, name=name, input=params)


def thinking_block(text: str, signature: str = "sig") -> FakeBlock:
    return FakeBlock(type="thinking", thinking=text, signature=signature)


class FakeUsage:
    def __init__(self, input_tokens: int, output_tokens: int) -> None:
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens


class FakeStopDetails:
    def __init__(self, category: Optional[str], explanation: Optional[str]) -> None:
        self.category = category
        self.explanation = explanation


class FakeResponse:
    """A Messages API response shaped like the SDK's."""

    def __init__(
        self,
        content: list,
        stop_reason: str,
        *,
        model: str = "claude-opus-5",
        input_tokens: int = 1_000,
        output_tokens: int = 100,
        stop_details: Optional[FakeStopDetails] = None,
    ) -> None:
        self.content = content
        self.stop_reason = stop_reason
        self.model = model
        self.usage = FakeUsage(input_tokens, output_tokens)
        self.stop_details = stop_details


class FakeMessages:
    """Records every call and validates its shape before answering.

    Every test that goes through this fake — the whole suite, not just the
    ones that ask for it — gets its request checked against the real SDK's
    request type plus a handful of hand-written structural rules. See
    tests/request_validation.py for exactly what that does and does not
    catch.
    """

    def __init__(self, responses: list) -> None:
        self._responses = list(responses)
        self.calls: list[dict] = []

    def create(self, **kwargs: Any) -> FakeResponse:
        validate_request(kwargs)
        self.calls.append(kwargs)
        return self._next(kwargs)

    def stream(self, **kwargs: Any) -> "FakeMessageStream":
        validate_request(kwargs)
        self.calls.append(kwargs)
        return FakeMessageStream(self._next(kwargs))

    def _next(self, kwargs: dict[str, Any]) -> FakeResponse:
        if not self._responses:
            raise AssertionError(
                "The agent made more model calls than the test canned."
            )
        next_item = self._responses.pop(0)
        if isinstance(next_item, BaseException):
            # Canning an exception simulates a failed call (rate limit,
            # 5xx, connection error) for retry tests, without a real
            # network round trip.
            raise next_item
        return next_item


class FakeMessageStream:
    """Stands in for the SDK's `MessageStreamManager`.

    Splits each text block's text into two chunks so a test can tell
    "the callback saw incremental deltas" apart from "the callback saw
    the whole answer in one shot" — the real SDK's own chunk boundaries
    are arbitrary, so nothing downstream should depend on exactly where
    a chunk splits.
    """

    def __init__(self, response: FakeResponse) -> None:
        self._response = response

    def __enter__(self) -> "FakeMessageStream":
        return self

    def __exit__(self, *exc_info: Any) -> None:
        return None

    @property
    def text_stream(self):
        for block in self._response.content:
            if getattr(block, "type", None) != "text":
                continue
            text = block.text
            midpoint = len(text) // 2
            if midpoint:
                yield text[:midpoint]
                yield text[midpoint:]
            elif text:
                yield text

    def get_final_message(self) -> FakeResponse:
        return self._response


class FakeClient:
    """Stands in for `anthropic.Anthropic()`."""

    def __init__(self, responses: list) -> None:
        self.messages = FakeMessages(responses)


class ManualClock:
    """A clock the test advances by hand."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def make_config(
    *,
    max_steps: int = 10,
    max_cost_usd: Optional[float] = None,
    max_wall_clock_seconds: Optional[float] = None,
    requires_approval_for: Optional[list[str]] = None,
) -> AgentConfig:
    return AgentConfig(
        name="researcher",
        model="claude-opus-5",
        system_prompt="You are a diligent researcher.",
        max_steps=max_steps,
        max_cost_usd=max_cost_usd,
        max_wall_clock_seconds=max_wall_clock_seconds,
        requires_approval_for=requires_approval_for or [],
    )


def make_registry(calls: Optional[list] = None) -> ToolRegistry:
    """A registry with a search tool and a gated send_email tool."""
    registry = ToolRegistry()

    def search_web(query: str) -> dict:
        if calls is not None:
            calls.append(("search_web", query))
        return {"query": query, "hits": ["result one"]}

    def send_email(to: str) -> str:
        if calls is not None:
            calls.append(("send_email", to))
        raise AssertionError("gated tool must never execute")

    def delete_file(path: str) -> str:
        if calls is not None:
            calls.append(("delete_file", path))
        return f"deleted {path}"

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
    registry.register(
        ToolSchema(
            name="delete_file",
            description="Delete a file.",
            params={"path": {"type": "string"}},
            required=["path"],
        ),
        delete_file,
    )
    return registry


def event_types(state) -> list[EventType]:
    return [event.type for event in state.events]


# ---------------------------------------------------------------------------
# Simple completion
# ---------------------------------------------------------------------------


def test_simple_completion() -> None:
    client = FakeClient([FakeResponse([text_block("The answer is 42.")], "end_turn")])
    agent = Agent(make_config(), make_registry(), client=client)

    state = agent.run("What is the answer?")

    assert state.status is RunStatus.COMPLETE
    assert state.final_answer == "The answer is 42."
    assert state.goal == "What is the answer?"
    assert event_types(state) == [
        EventType.AGENT_START,
        EventType.LLM_CALL,  # request
        EventType.LLM_CALL,  # response
        EventType.AGENT_COMPLETE,
    ]


def test_run_id_is_used_and_stamped_on_events() -> None:
    client = FakeClient([FakeResponse([text_block("done")], "end_turn")])
    agent = Agent(make_config(), make_registry(), client=client)

    state = agent.run("goal", run_id="run-a")

    assert state.run_id == "run-a"
    assert {event.run_id for event in state.events} == {"run-a"}


def test_completion_prices_the_llm_call() -> None:
    client = FakeClient(
        [
            FakeResponse(
                [text_block("done")],
                "end_turn",
                input_tokens=1_000_000,
                output_tokens=1_000_000,
            )
        ]
    )
    agent = Agent(make_config(), make_registry(), client=client)

    state = agent.run("goal")

    # Opus 5: $5/1M in + $25/1M out.
    assert state.total_cost_usd == pytest.approx(30.00)


def test_request_carries_the_registry_tools_and_system_prompt() -> None:
    client = FakeClient([FakeResponse([text_block("done")], "end_turn")])
    agent = Agent(make_config(), make_registry(), client=client)

    agent.run("goal")

    request = client.messages.calls[0]
    assert request["model"] == "claude-opus-5"
    assert request["system"] == "You are a diligent researcher."
    assert [tool["name"] for tool in request["tools"]] == [
        "search_web",
        "send_email",
        "delete_file",
    ]
    assert request["messages"] == [{"role": "user", "content": "goal"}]


def test_tool_call_round_trip() -> None:
    calls: list = []
    client = FakeClient(
        [
            FakeResponse(
                [tool_use_block("tu_1", "search_web", {"query": "agents"})],
                "tool_use",
            ),
            FakeResponse([text_block("Found it.")], "end_turn"),
        ]
    )
    agent = Agent(make_config(), make_registry(calls), client=client)

    state = agent.run("find agents")

    assert state.status is RunStatus.COMPLETE
    assert state.final_answer == "Found it."
    assert calls == [("search_web", "agents")]
    assert event_types(state) == [
        EventType.AGENT_START,
        EventType.LLM_CALL,
        EventType.LLM_CALL,
        EventType.TOOL_CALL,
        EventType.TOOL_RESULT,
        EventType.LLM_CALL,
        EventType.LLM_CALL,
        EventType.AGENT_COMPLETE,
    ]

    # The tool result was fed back into the conversation.
    followup = client.messages.calls[1]["messages"]
    assert followup[1]["role"] == "assistant"
    assert followup[2]["role"] == "user"
    assert followup[2]["content"][0]["type"] == "tool_result"
    assert followup[2]["content"][0]["tool_use_id"] == "tu_1"
    assert followup[2]["content"][0]["is_error"] is False


def test_tool_results_are_cached_within_a_run() -> None:
    calls: list = []
    client = FakeClient(
        [
            FakeResponse(
                [tool_use_block("tu_1", "search_web", {"query": "agents"})],
                "tool_use",
            ),
            FakeResponse(
                [tool_use_block("tu_2", "search_web", {"query": "agents"})],
                "tool_use",
            ),
            FakeResponse([text_block("Done.")], "end_turn"),
        ]
    )
    agent = Agent(make_config(), make_registry(calls), client=client)

    state = agent.run("goal")

    assert state.status is RunStatus.COMPLETE
    # Two logical tool calls, one real execution.
    assert calls == [("search_web", "agents")]
    assert event_types(state).count(EventType.TOOL_RESULT) == 2


def test_failing_tool_is_reported_back_to_the_model_not_raised() -> None:
    registry = ToolRegistry()
    registry.register(
        ToolSchema(
            name="broken",
            description="Always fails.",
            params={},
            required=[],
        ),
        lambda: (_ for _ in ()).throw(RuntimeError("upstream is down")),
    )
    client = FakeClient(
        [
            FakeResponse([tool_use_block("tu_1", "broken", {})], "tool_use"),
            FakeResponse([text_block("Recovered.")], "end_turn"),
        ]
    )
    agent = Agent(make_config(), registry, client=client, sleep_fn=lambda _: None)

    state = agent.run("goal")

    assert state.status is RunStatus.COMPLETE
    tool_result = client.messages.calls[1]["messages"][2]["content"][0]
    assert tool_result["is_error"] is True
    assert "RuntimeError" in tool_result["content"]


# ---------------------------------------------------------------------------
# Budget enforcement
# ---------------------------------------------------------------------------


def test_step_limit_hit_mid_run() -> None:
    client = FakeClient(
        [
            FakeResponse(
                [tool_use_block("tu_1", "search_web", {"query": "a"})],
                "tool_use",
            ),
            FakeResponse(
                [tool_use_block("tu_2", "search_web", {"query": "b"})],
                "tool_use",
            ),
        ]
    )
    agent = Agent(make_config(max_steps=2), make_registry(), client=client)

    state = agent.run("goal")

    assert state.status is RunStatus.BUDGET_EXCEEDED
    assert state.final_answer is None
    assert event_types(state)[-1] is EventType.BUDGET_EXCEEDED


def test_budget_event_matches_what_the_guard_produced() -> None:
    """The logged event is the guard's own payload, not a re-encoding."""
    client = FakeClient(
        [
            FakeResponse(
                [tool_use_block("tu_1", "search_web", {"query": "a"})],
                "tool_use",
            ),
        ]
    )
    agent = Agent(make_config(max_steps=1), make_registry(), client=client)

    state = agent.run("goal")
    breach = state.events[-1]

    # Reproduce the breach independently and compare payloads.
    with pytest.raises(BudgetExceededError) as excinfo:
        BudgetGuard(max_cost_usd=None, max_steps=1).check(
            breach.payload["current_cost_usd"],
            breach.payload["current_steps"],
            breach.payload["elapsed_seconds"],
        )
    expected = excinfo.value

    assert breach.type is expected.event_type is EventType.BUDGET_EXCEEDED
    assert breach.payload == expected.to_payload()
    assert breach.payload["limit"] == "steps"
    assert breach.payload["limit_value"] == 1
    assert breach.payload["current_value"] == 1


def test_cost_limit_hit_mid_run() -> None:
    client = FakeClient(
        [
            FakeResponse(
                [tool_use_block("tu_1", "search_web", {"query": "a"})],
                "tool_use",
                input_tokens=1_000_000,
                output_tokens=1_000_000,
            ),
            FakeResponse([text_block("never reached")], "end_turn"),
        ]
    )
    # $30 spent on the first call, against a $10 ceiling.
    agent = Agent(make_config(max_cost_usd=10.0), make_registry(), client=client)

    state = agent.run("goal")

    assert state.status is RunStatus.BUDGET_EXCEEDED
    assert state.events[-1].payload["limit"] == "cost_usd"
    assert state.total_cost_usd == pytest.approx(30.00)


def test_wall_clock_limit_hit_mid_run() -> None:
    clock = ManualClock()
    client = FakeClient(
        [
            FakeResponse(
                [tool_use_block("tu_1", "search_web", {"query": "a"})],
                "tool_use",
            ),
            FakeResponse([text_block("never reached")], "end_turn"),
        ]
    )
    registry = make_registry()

    def slow_search(query: str) -> dict:
        clock.advance(400.0)
        return {"query": query}

    registry.register(
        registry.get_schema("search_web"), slow_search, replace=True
    )
    agent = Agent(
        make_config(max_wall_clock_seconds=300.0),
        registry,
        client=client,
        time_fn=clock,
    )

    state = agent.run("goal")

    assert state.status is RunStatus.BUDGET_EXCEEDED
    assert state.events[-1].payload["limit"] == "wall_clock_seconds"


def test_budget_breach_does_not_raise_past_run() -> None:
    client = FakeClient([])
    agent = Agent(make_config(max_steps=0), make_registry(), client=client)

    state = agent.run("goal")  # must not raise

    assert state.status is RunStatus.BUDGET_EXCEEDED
    assert client.messages.calls == []  # the guard ran before the model call


# ---------------------------------------------------------------------------
# Permission enforcement
# ---------------------------------------------------------------------------


def test_permission_denied_stops_the_run() -> None:
    calls: list = []
    client = FakeClient(
        [
            FakeResponse(
                [tool_use_block("tu_1", "delete_file", {"path": "/etc/passwd"})],
                "tool_use",
            ),
        ]
    )
    agent = Agent(
        make_config(),
        make_registry(calls),
        client=client,
        allowed_tools=["search_web"],
    )

    state = agent.run("goal")

    assert state.status is RunStatus.FAILED
    assert calls == []  # the tool never ran
    assert state.events[-1].type is EventType.PERMISSION_DENIED
    assert state.events[-1].payload["tool_name"] == "delete_file"
    assert state.events[-1].payload["allowed_tools"] == ["search_web"]


def test_permitted_tool_runs_when_an_allowlist_is_in_force() -> None:
    calls: list = []
    client = FakeClient(
        [
            FakeResponse(
                [tool_use_block("tu_1", "search_web", {"query": "a"})],
                "tool_use",
            ),
            FakeResponse([text_block("Done.")], "end_turn"),
        ]
    )
    agent = Agent(
        make_config(),
        make_registry(calls),
        client=client,
        allowed_tools=["search_web"],
    )

    state = agent.run("goal")

    assert state.status is RunStatus.COMPLETE
    assert calls == [("search_web", "a")]


# ---------------------------------------------------------------------------
# Approval gating
# ---------------------------------------------------------------------------


def test_approval_required_tool_pauses_the_run() -> None:
    calls: list = []
    client = FakeClient(
        [
            FakeResponse(
                [tool_use_block("tu_1", "send_email", {"to": "a@example.com"})],
                "tool_use",
            ),
        ]
    )
    agent = Agent(
        make_config(requires_approval_for=["send_email"]),
        make_registry(calls),
        client=client,
    )

    state = agent.run("email someone")

    assert state.status is RunStatus.WAITING_APPROVAL
    assert calls == []  # gated tool never executed
    assert state.final_answer is None

    approval = state.events[-1]
    assert approval.type is EventType.APPROVAL_REQUESTED
    assert approval.payload["tool_name"] == "send_email"
    assert approval.payload["params"] == {"to": "a@example.com"}


def test_approval_stops_the_loop_immediately() -> None:
    """No further model calls after an approval pause."""
    client = FakeClient(
        [
            FakeResponse(
                [tool_use_block("tu_1", "send_email", {"to": "a@example.com"})],
                "tool_use",
            ),
        ]
    )
    agent = Agent(
        make_config(requires_approval_for=["send_email"]),
        make_registry(),
        client=client,
    )

    state = agent.run("goal")

    assert state.status is RunStatus.WAITING_APPROVAL
    assert len(client.messages.calls) == 1


def test_ungated_tools_still_run_when_another_is_gated() -> None:
    calls: list = []
    client = FakeClient(
        [
            FakeResponse(
                [tool_use_block("tu_1", "search_web", {"query": "a"})],
                "tool_use",
            ),
            FakeResponse([text_block("Done.")], "end_turn"),
        ]
    )
    agent = Agent(
        make_config(requires_approval_for=["send_email"]),
        make_registry(calls),
        client=client,
    )

    state = agent.run("goal")

    assert state.status is RunStatus.COMPLETE
    assert calls == [("search_web", "a")]


# ---------------------------------------------------------------------------
# Replay
# ---------------------------------------------------------------------------


def recorded_run(tmp_path, name: str = "run.jsonl"):
    """Record a two-turn run with a tool call, and return (path, state)."""
    path = tmp_path / name
    client = FakeClient(
        [
            FakeResponse(
                [tool_use_block("tu_1", "search_web", {"query": "agents"})],
                "tool_use",
            ),
            FakeResponse([text_block("Found it.")], "end_turn"),
        ]
    )
    agent = Agent(
        make_config(), make_registry(), client=client, event_log_path=path
    )
    state = agent.run("find agents", run_id="run-original")
    return path, state


def test_replay_reproduces_the_original_run(tmp_path) -> None:
    path, original = recorded_run(tmp_path)
    calls: list = []

    # No canned responses and no client: a replay that touched the network
    # would fail loudly here.
    agent = Agent(make_config(), make_registry(calls), client=FakeClient([]))
    replayed = agent.run("find agents", run_id="run-replay", replay_from=path)

    assert replayed.status is original.status is RunStatus.COMPLETE
    assert replayed.final_answer == original.final_answer == "Found it."
    assert len(replayed.events) == len(original.events)
    assert event_types(replayed) == event_types(original)
    assert replayed.total_cost_usd == pytest.approx(original.total_cost_usd)
    assert calls == []  # no real tool ran either


def test_replay_reproduces_event_payloads(tmp_path) -> None:
    path, original = recorded_run(tmp_path)

    agent = Agent(make_config(), make_registry(), client=FakeClient([]))
    replayed = agent.run("find agents", replay_from=path)

    for original_event, replayed_event in zip(original.events, replayed.events):
        assert original_event.type is replayed_event.type
        if original_event.type is EventType.TOOL_RESULT:
            assert (
                original_event.payload["response"]
                == replayed_event.payload["response"]
            )
        if original_event.payload.get("phase") == "response":
            assert (
                original_event.payload["input_hash"]
                == replayed_event.payload["input_hash"]
            )
            assert (
                original_event.payload["response"]
                == replayed_event.payload["response"]
            )


def test_replay_does_not_append_to_the_recording(tmp_path) -> None:
    path, _ = recorded_run(tmp_path)
    before = path.read_text(encoding="utf-8")

    agent = Agent(make_config(), make_registry(), client=FakeClient([]))
    agent.run("find agents", replay_from=path)

    assert path.read_text(encoding="utf-8") == before


def test_replay_of_a_changed_goal_raises_mismatch(tmp_path) -> None:
    """A different first request was never recorded — that is a mismatch."""
    path, _ = recorded_run(tmp_path)

    agent = Agent(make_config(), make_registry(), client=FakeClient([]))

    with pytest.raises(ReplayMismatchError):
        agent.run("a completely different goal", replay_from=path)


def test_replay_of_a_changed_system_prompt_raises_mismatch(tmp_path) -> None:
    """The request hash covers the whole request, prompt included."""
    path, _ = recorded_run(tmp_path)

    changed = make_config()
    changed.system_prompt = "You are a different agent."
    agent = Agent(changed, make_registry(), client=FakeClient([]))

    with pytest.raises(ReplayMismatchError):
        agent.run("find agents", replay_from=path)


# ---------------------------------------------------------------------------
# Divergence propagation
# ---------------------------------------------------------------------------


def drop_second_tool_result(source, destination) -> None:
    """Write a recording with the duplicate TOOL_RESULT removed.

    Stands in for a recording made by code that called the tool once where
    the current code calls it twice.
    """
    kept: list[str] = []
    seen_tool_result = False
    for line in source.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        event = json.loads(line)
        if event["type"] == EventType.TOOL_RESULT.value:
            if seen_tool_result:
                continue  # drop the second occurrence
            seen_tool_result = True
        kept.append(line)
    destination.write_text("\n".join(kept) + "\n", encoding="utf-8")


def test_replay_divergence_propagates_out_of_run(tmp_path) -> None:
    """An extra call the recording does not hold must surface, not be swallowed.

    The agent's generic error handler would otherwise record this as an
    AGENT_ERROR and return a FAILED RunState, hiding the real problem.
    """
    # Record a run whose single response asks for the same tool twice, so
    # the recording holds two results under one input hash.
    path = tmp_path / "run.jsonl"
    client = FakeClient(
        [
            FakeResponse(
                [
                    tool_use_block("tu_1", "search_web", {"query": "agents"}),
                    tool_use_block("tu_2", "search_web", {"query": "agents"}),
                ],
                "tool_use",
            ),
            FakeResponse([text_block("Found it.")], "end_turn"),
        ]
    )
    agent = Agent(
        make_config(), make_registry(), client=client, event_log_path=path
    )
    original = agent.run("find agents")
    assert original.status is RunStatus.COMPLETE
    assert event_types(original).count(EventType.TOOL_RESULT) == 2

    # A recording from code that made that call only once.
    thinner = tmp_path / "thinner.jsonl"
    drop_second_tool_result(path, thinner)

    replay_agent = Agent(make_config(), make_registry(), client=FakeClient([]))

    with pytest.raises(ReplayDivergenceError) as excinfo:
        replay_agent.run("find agents", replay_from=thinner)

    error = excinfo.value
    assert error.event_type is EventType.TOOL_RESULT
    assert error.recorded_count == 1
    assert error.requested_count == 2


def test_intact_recording_of_the_same_run_replays_cleanly(tmp_path) -> None:
    """The divergence above is caused by the thinning, not the duplicate call."""
    path = tmp_path / "run.jsonl"
    client = FakeClient(
        [
            FakeResponse(
                [
                    tool_use_block("tu_1", "search_web", {"query": "agents"}),
                    tool_use_block("tu_2", "search_web", {"query": "agents"}),
                ],
                "tool_use",
            ),
            FakeResponse([text_block("Found it.")], "end_turn"),
        ]
    )
    agent = Agent(
        make_config(), make_registry(), client=client, event_log_path=path
    )
    original = agent.run("find agents")

    replay_agent = Agent(make_config(), make_registry(), client=FakeClient([]))
    replayed = replay_agent.run("find agents", replay_from=path)

    assert replayed.final_answer == original.final_answer
    assert len(replayed.events) == len(original.events)


def test_divergence_is_not_recorded_as_an_agent_error(tmp_path) -> None:
    """A propagating divergence must not be converted into a FAILED state."""
    path = tmp_path / "run.jsonl"
    client = FakeClient(
        [
            FakeResponse(
                [
                    tool_use_block("tu_1", "search_web", {"query": "agents"}),
                    tool_use_block("tu_2", "search_web", {"query": "agents"}),
                ],
                "tool_use",
            ),
            FakeResponse([text_block("Found it.")], "end_turn"),
        ]
    )
    Agent(
        make_config(), make_registry(), client=client, event_log_path=path
    ).run("find agents")

    thinner = tmp_path / "thinner.jsonl"
    drop_second_tool_result(path, thinner)

    replay_agent = Agent(make_config(), make_registry(), client=FakeClient([]))
    outcome: Any = None
    try:
        outcome = replay_agent.run("find agents", replay_from=thinner)
    except ReplayDivergenceError:
        outcome = "raised"

    assert outcome == "raised"  # not a FAILED RunState


def test_ordinary_exceptions_are_still_recorded_as_agent_errors() -> None:
    """The narrow replay re-raise must not disable generic error handling."""

    class ExplodingMessages:
        calls: list = []

        def create(self, **kwargs):
            raise ValueError("client blew up")

    class ExplodingClient:
        def __init__(self) -> None:
            self.messages = ExplodingMessages()

    agent = Agent(make_config(), make_registry(), client=ExplodingClient())
    state = agent.run("goal")

    assert state.status is RunStatus.FAILED
    assert state.events[-1].type is EventType.AGENT_ERROR
    assert "ValueError" in state.events[-1].payload["error"]


# ---------------------------------------------------------------------------
# Recording shape
# ---------------------------------------------------------------------------


def test_run_is_recorded_to_the_event_log_path(tmp_path) -> None:
    path, state = recorded_run(tmp_path)

    reloaded = EventLog.from_jsonl(path)

    assert len(reloaded) == len(state.events)
    assert [event.type for event in reloaded.get_events()] == event_types(state)


def test_only_the_response_event_is_indexed_for_replay(tmp_path) -> None:
    """One recorded response per logical call keeps exhaustion counts honest."""
    path, state = recorded_run(tmp_path)

    llm_events = [e for e in state.events if e.type is EventType.LLM_CALL]
    hashed = [e for e in llm_events if "input_hash" in e.payload]

    assert len(llm_events) == 4  # two calls, request + response each
    assert len(hashed) == 2  # only the response events carry the replay key
    assert all(e.payload["phase"] == "response" for e in hashed)


# ---------------------------------------------------------------------------
# Iteration backstop
# ---------------------------------------------------------------------------


class EndlessClient:
    """A model that never stops asking for tools."""

    def __init__(self) -> None:
        self.messages = self
        self.calls: list = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return FakeResponse(
            [tool_use_block(f"tu_{len(self.calls)}", "search_web", {"query": "q"})],
            "tool_use",
        )


def unlimited_config() -> AgentConfig:
    return AgentConfig(
        name="researcher",
        model="claude-opus-5",
        system_prompt="s",
        max_steps=None,
        max_cost_usd=None,
        max_wall_clock_seconds=None,
        requires_approval_for=[],
    )


def test_unlimited_budget_still_terminates() -> None:
    """Every ceiling None must not mean an unbounded loop."""
    client = EndlessClient()
    agent = Agent(unlimited_config(), make_registry(), client=client)

    state = agent.run("go forever")

    assert state.status is RunStatus.BUDGET_EXCEEDED
    assert len(client.calls) == DEFAULT_MAX_ITERATIONS
    breach = state.events[-1]
    assert breach.type is EventType.BUDGET_EXCEEDED
    assert breach.payload["limit"] == "iterations"
    assert breach.payload["limit_value"] == DEFAULT_MAX_ITERATIONS


def test_max_iterations_is_configurable() -> None:
    client = EndlessClient()
    agent = Agent(unlimited_config(), make_registry(), client=client, max_iterations=3)

    state = agent.run("go")

    assert len(client.calls) == 3
    assert state.events[-1].payload["limit"] == "iterations"


def test_a_budget_ceiling_still_trips_before_the_backstop() -> None:
    """The backstop is a floor on safety, not a replacement for budgets."""
    client = EndlessClient()
    config = unlimited_config()
    config.max_steps = 2
    agent = Agent(config, make_registry(), client=client, max_iterations=50)

    state = agent.run("go")

    assert len(client.calls) == 2
    assert state.events[-1].payload["limit"] == "steps"


# ---------------------------------------------------------------------------
# Thinking-block round trip
#
# Anthropic requires thinking blocks on an assistant turn to be echoed back
# to the API unchanged on the next request to the same model — dropping or
# editing them is a 400. _normalize_response reduces a response to only the
# blocks the loop acts on (text, tool_use); if it silently drops thinking
# blocks, a run using extra_request_params={"thinking": ...} would build a
# malformed history the moment the model thinks before calling a tool.
# ---------------------------------------------------------------------------


def test_thinking_blocks_survive_into_the_next_request() -> None:
    client = FakeClient(
        [
            FakeResponse(
                [
                    thinking_block("considering which tool to use", "sig-1"),
                    tool_use_block("tu_1", "search_web", {"query": "agents"}),
                ],
                "tool_use",
            ),
            FakeResponse([text_block("Found it.")], "end_turn"),
        ]
    )
    agent = Agent(
        make_config(),
        make_registry(),
        client=client,
        extra_request_params={"thinking": {"type": "adaptive"}},
    )

    state = agent.run("find agents")

    assert state.status is RunStatus.COMPLETE
    # The second request's history must carry the thinking block from the
    # first response back unchanged, alongside the tool_use it preceded.
    followup_assistant_turn = client.messages.calls[1]["messages"][1]
    assert followup_assistant_turn["role"] == "assistant"
    block_types = [b["type"] for b in followup_assistant_turn["content"]]
    assert "thinking" in block_types, (
        "thinking block was dropped from the replayed history — this is "
        "exactly the failure mode flagged in review: a run using adaptive "
        "thinking would send a malformed request on its second turn"
    )
    thinking = next(
        b for b in followup_assistant_turn["content"] if b["type"] == "thinking"
    )
    assert thinking["thinking"] == "considering which tool to use"
    assert thinking["signature"] == "sig-1"


def test_thinking_block_content_is_preserved_byte_for_byte() -> None:
    """Not just present — unchanged. The API rejects an edited thinking block."""
    original_text = "step 1: check the cache\nstep 2: call search_web"
    client = FakeClient(
        [
            FakeResponse(
                [
                    thinking_block(original_text, "sig-exact"),
                    tool_use_block("tu_1", "search_web", {"query": "x"}),
                ],
                "tool_use",
            ),
            FakeResponse([text_block("done")], "end_turn"),
        ]
    )
    agent = Agent(
        make_config(),
        make_registry(),
        client=client,
        extra_request_params={"thinking": {"type": "adaptive"}},
    )

    agent.run("goal")

    sent = client.messages.calls[1]["messages"][1]["content"]
    thinking = next(b for b in sent if b["type"] == "thinking")
    assert thinking["thinking"] == original_text
    assert thinking["signature"] == "sig-exact"


def test_thinking_only_turn_is_still_a_valid_request() -> None:
    """A turn that only thinks (no tool_use, no text) must not vanish."""
    client = FakeClient(
        [
            FakeResponse(
                [
                    thinking_block("just reasoning, no tool call needed"),
                    text_block("Here is my answer."),
                ],
                "end_turn",
            ),
        ]
    )
    agent = Agent(
        make_config(),
        make_registry(),
        client=client,
        extra_request_params={"thinking": {"type": "adaptive"}},
    )

    state = agent.run("goal")

    assert state.status is RunStatus.COMPLETE
    assert state.final_answer == "Here is my answer."


# ---------------------------------------------------------------------------
# Model refusal
#
# A "refusal" stop_reason means the model declined rather than answered.
# Reporting that as an ordinary COMPLETE (with whatever, possibly empty,
# text came back) would tell a caller checking .status that the run
# succeeded when it did not — this is what these tests guard against.
# ---------------------------------------------------------------------------


def test_refusal_is_not_reported_as_complete() -> None:
    client = FakeClient(
        [FakeResponse([], "refusal", stop_details=FakeStopDetails("cyber", "policy"))]
    )
    agent = Agent(make_config(), make_registry(), client=client)

    state = agent.run("do something risky")

    assert state.status is RunStatus.FAILED
    assert state.status is not RunStatus.COMPLETE
    assert state.final_answer is None  # never silently set to ""


def test_refusal_is_logged_as_its_own_event_type() -> None:
    client = FakeClient([FakeResponse([], "refusal")])
    agent = Agent(make_config(), make_registry(), client=client)

    state = agent.run("goal")

    assert state.events[-1].type is EventType.MODEL_REFUSED
    assert state.events[-1].type is not EventType.AGENT_COMPLETE
    assert state.events[-1].type is not EventType.AGENT_ERROR


def test_refusal_stop_details_are_captured_when_present() -> None:
    client = FakeClient(
        [
            FakeResponse(
                [],
                "refusal",
                stop_details=FakeStopDetails("cyber", "declined for policy reasons"),
            )
        ]
    )
    agent = Agent(make_config(), make_registry(), client=client)

    state = agent.run("goal")

    details = state.events[-1].payload["stop_details"]
    assert details == {"category": "cyber", "explanation": "declined for policy reasons"}


def test_refusal_without_stop_details_still_completes_the_run() -> None:
    """Not every refusal surface sets stop_details — must not crash on None."""
    client = FakeClient([FakeResponse([], "refusal")])
    agent = Agent(make_config(), make_registry(), client=client)

    state = agent.run("goal")

    assert state.status is RunStatus.FAILED
    assert state.events[-1].payload["stop_details"] is None


def test_refusal_partway_through_a_tool_call_sequence() -> None:
    """A refusal after a successful tool call still ends the run, not COMPLETE."""
    calls: list = []
    client = FakeClient(
        [
            FakeResponse(
                [tool_use_block("tu_1", "search_web", {"query": "x"})], "tool_use"
            ),
            FakeResponse([], "refusal"),
        ]
    )
    agent = Agent(make_config(), make_registry(calls), client=client)

    state = agent.run("goal")

    assert calls == [("search_web", "x")]  # the tool call before the refusal ran
    assert state.status is RunStatus.FAILED
    assert state.final_answer is None
    types = [e.type for e in state.events]
    assert EventType.TOOL_RESULT in types
    assert types[-1] is EventType.MODEL_REFUSED


def test_refusal_survives_an_event_log_round_trip(tmp_path) -> None:
    path = tmp_path / "run.jsonl"
    client = FakeClient(
        [FakeResponse([], "refusal", stop_details=FakeStopDetails("bio", "no"))]
    )
    agent = Agent(make_config(), make_registry(), client=client, event_log_path=path)

    agent.run("goal")
    reloaded = EventLog.from_jsonl(path)

    refusal = next(e for e in reloaded.get_events() if e.type is EventType.MODEL_REFUSED)
    assert refusal.payload["stop_details"] == {"category": "bio", "explanation": "no"}


# ---------------------------------------------------------------------------
# run_turn / resume_turn — persistent (chat) sessions
# ---------------------------------------------------------------------------


def test_run_turn_mutates_messages_and_persists_history_across_turns() -> None:
    client = FakeClient(
        [
            FakeResponse([text_block("hi there")], "end_turn"),
            FakeResponse([text_block("still here")], "end_turn"),
        ]
    )
    agent = Agent(make_config(), make_registry(), client=client)
    messages: list = []

    first = agent.run_turn(messages, "hello", run_id="turn-1")
    assert first.status is RunStatus.COMPLETE
    assert first.final_answer == "hi there"
    assert messages[0] == {"role": "user", "content": "hello"}

    second = agent.run_turn(messages, "are you still there?", run_id="turn-2")
    assert second.status is RunStatus.COMPLETE
    assert second.final_answer == "still here"

    # The second call's request carries the whole conversation, not just
    # this turn's new message.
    second_request = client.messages.calls[-1]
    assert len(second_request["messages"]) > 1
    assert any(m.get("content") == "hello" for m in second_request["messages"])


def test_run_turn_gives_each_turn_its_own_run_id() -> None:
    client = FakeClient(
        [
            FakeResponse([text_block("a")], "end_turn"),
            FakeResponse([text_block("b")], "end_turn"),
        ]
    )
    agent = Agent(make_config(), make_registry(), client=client)
    messages: list = []

    first = agent.run_turn(messages, "one", run_id="turn-1")
    second = agent.run_turn(messages, "two", run_id="turn-2")

    assert first.run_id == "turn-1"
    assert second.run_id == "turn-2"
    # Each state's events are scoped to its own turn, not the whole session.
    assert all(e.run_id == "turn-1" for e in first.events)
    assert all(e.run_id == "turn-2" for e in second.events)


def test_resume_turn_continues_the_live_list_after_approval() -> None:
    client = FakeClient(
        [
            FakeResponse(
                [tool_use_block("tu_1", "delete_file", {"path": "x.txt"})], "tool_use"
            ),
            FakeResponse([text_block("deleted it")], "end_turn"),
        ]
    )
    config = make_config(requires_approval_for=["delete_file"])
    agent = Agent(config, make_registry(), client=client)
    messages: list = []

    paused = agent.run_turn(messages, "delete x.txt", run_id="turn-1")
    assert paused.status is RunStatus.WAITING_APPROVAL
    # The assistant's turn (with the gated call) is already in messages;
    # nothing after it yet.
    assert messages[-1]["role"] == "assistant"

    resumed = agent.resume_turn(messages, paused, approved=True)

    assert resumed.status is RunStatus.COMPLETE
    assert resumed.final_answer == "deleted it"
    # The whole exchange, including the tool_result and final answer
    # turns, is now part of the live list.
    assert messages[0] == {"role": "user", "content": "delete x.txt"}
    assert any(
        isinstance(m.get("content"), list)
        and any(b.get("type") == "tool_result" for b in m["content"])
        for m in messages
    )


def test_resume_turn_denial_records_it_and_run_continues() -> None:
    client = FakeClient(
        [
            FakeResponse(
                [tool_use_block("tu_1", "delete_file", {"path": "x.txt"})], "tool_use"
            ),
            FakeResponse([text_block("okay, I will not delete it")], "end_turn"),
        ]
    )
    config = make_config(requires_approval_for=["delete_file"])
    agent = Agent(config, make_registry(), client=client)
    messages: list = []

    paused = agent.run_turn(messages, "delete x.txt", run_id="turn-1")
    resumed = agent.resume_turn(messages, paused, approved=False)

    assert resumed.status is RunStatus.COMPLETE
    assert resumed.final_answer == "okay, I will not delete it"
    assert EventType.APPROVAL_DENIED in [e.type for e in resumed.events]


def test_resume_turn_raises_if_not_waiting_for_approval() -> None:
    client = FakeClient([FakeResponse([text_block("done")], "end_turn")])
    agent = Agent(make_config(), make_registry(), client=client)
    messages: list = []
    state = agent.run_turn(messages, "hi", run_id="turn-1")

    with pytest.raises(ValueError, match="not.*WAITING_APPROVAL"):
        agent.resume_turn(messages, state, approved=True)


def test_resume_turn_raises_if_messages_do_not_match_the_paused_turn() -> None:
    client = FakeClient(
        [
            FakeResponse(
                [tool_use_block("tu_1", "delete_file", {"path": "x.txt"})], "tool_use"
            ),
        ]
    )
    config = make_config(requires_approval_for=["delete_file"])
    agent = Agent(config, make_registry(), client=client)
    messages: list = []
    paused = agent.run_turn(messages, "delete x.txt", run_id="turn-1")

    with pytest.raises(ValueError, match="does not end in the assistant turn"):
        agent.resume_turn([], paused, approved=True)


# ---------------------------------------------------------------------------
# Model-call retry
# ---------------------------------------------------------------------------

_FAKE_REQUEST = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")


def _status_error(cls: type, status_code: int, message: str = "failed") -> Exception:
    return cls(message, response=httpx2.Response(status_code, request=_FAKE_REQUEST), body=None)


def test_retryable_error_is_retried_and_the_run_completes() -> None:
    sleeps: list[float] = []
    client = FakeClient(
        [
            _status_error(anthropic.RateLimitError, 429),
            FakeResponse([text_block("done")], "end_turn"),
        ]
    )
    agent = Agent(
        make_config(), make_registry(), client=client, sleep_fn=sleeps.append
    )

    state = agent.run("goal")

    assert state.status is RunStatus.COMPLETE
    assert state.final_answer == "done"
    assert len(client.messages.calls) == 2  # the failed attempt, then the retry
    assert sleeps == [0.5]  # DEFAULT_LLM_BACKOFF_BASE_SECONDS * 2**0
    assert event_types(state) == [
        EventType.AGENT_START,
        EventType.LLM_CALL,  # request -- logged once, before any retry
        EventType.LLM_CALL_RETRY,
        EventType.LLM_CALL,  # response -- from the retry that succeeded
        EventType.AGENT_COMPLETE,
    ]
    retry_event = state.events[2]
    assert retry_event.payload["attempt"] == 1
    assert retry_event.payload["max_attempts"] == 3  # llm_max_retries=2 default
    assert "RateLimitError" in retry_event.payload["error"]


def test_retryable_error_backoff_doubles_each_attempt() -> None:
    sleeps: list[float] = []
    client = FakeClient(
        [
            _status_error(anthropic.InternalServerError, 500),
            _status_error(anthropic.ServiceUnavailableError, 503),
            FakeResponse([text_block("done")], "end_turn"),
        ]
    )
    agent = Agent(
        make_config(), make_registry(), client=client, sleep_fn=sleeps.append
    )

    state = agent.run("goal")

    assert state.status is RunStatus.COMPLETE
    assert sleeps == [0.5, 1.0]


def test_retries_exhausted_ends_the_run_failed() -> None:
    sleeps: list[float] = []
    client = FakeClient(
        [
            _status_error(anthropic.RateLimitError, 429),
            _status_error(anthropic.RateLimitError, 429),
            _status_error(anthropic.RateLimitError, 429),
        ]
    )
    agent = Agent(
        make_config(), make_registry(), client=client, sleep_fn=sleeps.append
    )

    state = agent.run("goal")

    assert state.status is RunStatus.FAILED
    assert len(client.messages.calls) == 3  # 1 attempt + 2 retries, all failed
    assert sleeps == [0.5, 1.0]  # no sleep after the final, non-retried failure
    assert state.events[-1].type is EventType.AGENT_ERROR
    assert "RateLimitError" in state.events[-1].payload["error"]


def test_non_retryable_error_is_not_retried() -> None:
    sleeps: list[float] = []
    client = FakeClient([_status_error(anthropic.BadRequestError, 400)])
    agent = Agent(
        make_config(), make_registry(), client=client, sleep_fn=sleeps.append
    )

    state = agent.run("goal")

    assert state.status is RunStatus.FAILED
    assert len(client.messages.calls) == 1  # never retried
    assert sleeps == []
    assert EventType.LLM_CALL_RETRY not in event_types(state)
    assert state.events[-1].type is EventType.AGENT_ERROR


def test_connection_error_is_retried() -> None:
    sleeps: list[float] = []
    client = FakeClient(
        [
            anthropic.APIConnectionError(request=_FAKE_REQUEST),
            FakeResponse([text_block("done")], "end_turn"),
        ]
    )
    agent = Agent(
        make_config(), make_registry(), client=client, sleep_fn=sleeps.append
    )

    state = agent.run("goal")

    assert state.status is RunStatus.COMPLETE
    assert sleeps == [0.5]


def test_llm_max_retries_is_configurable() -> None:
    sleeps: list[float] = []
    client = FakeClient(
        [
            _status_error(anthropic.RateLimitError, 429),
            _status_error(anthropic.RateLimitError, 429),
        ]
    )
    agent = Agent(
        make_config(),
        make_registry(),
        client=client,
        sleep_fn=sleeps.append,
        llm_max_retries=0,
    )

    state = agent.run("goal")

    assert state.status is RunStatus.FAILED
    assert len(client.messages.calls) == 1  # zero retries means one attempt total
    assert sleeps == []


def test_replay_never_retries(tmp_path) -> None:
    """Replay serves recorded responses; there's nothing transient to retry."""
    path, original = recorded_run(tmp_path)

    # No canned responses: a replay that made any real call (retried or not)
    # would fail loudly here.
    agent = Agent(make_config(), make_registry(), client=FakeClient([]))
    replayed = agent.run("find agents", replay_from=path)

    assert replayed.status is original.status is RunStatus.COMPLETE
    assert EventType.LLM_CALL_RETRY not in event_types(replayed)


# ---------------------------------------------------------------------------
# Streaming
# ---------------------------------------------------------------------------


def test_stream_callback_receives_incremental_text() -> None:
    chunks: list[str] = []
    client = FakeClient([FakeResponse([text_block("The answer is 42.")], "end_turn")])
    agent = Agent(
        make_config(), make_registry(), client=client, stream_callback=chunks.append
    )

    state = agent.run("What is the answer?")

    assert state.status is RunStatus.COMPLETE
    assert state.final_answer == "The answer is 42."
    assert len(chunks) > 1  # delivered as more than one piece
    assert "".join(chunks) == "The answer is 42."


def test_streamed_response_is_logged_and_priced_like_a_non_streamed_one() -> None:
    chunks: list[str] = []
    streamed_client = FakeClient(
        [
            FakeResponse(
                [text_block("done")], "end_turn", input_tokens=1000, output_tokens=100
            )
        ]
    )
    streamed_agent = Agent(
        make_config(),
        make_registry(),
        client=streamed_client,
        stream_callback=chunks.append,
    )
    plain_client = FakeClient(
        [
            FakeResponse(
                [text_block("done")], "end_turn", input_tokens=1000, output_tokens=100
            )
        ]
    )
    plain_agent = Agent(make_config(), make_registry(), client=plain_client)

    streamed_state = streamed_agent.run("goal", run_id="r")
    plain_state = plain_agent.run("goal", run_id="r")

    assert event_types(streamed_state) == event_types(plain_state)
    assert streamed_state.total_cost_usd == pytest.approx(plain_state.total_cost_usd)
    assert streamed_state.final_answer == plain_state.final_answer == "done"


def test_no_stream_callback_never_touches_the_streaming_path() -> None:
    """The default (no callback) uses plain `.create()`, exactly as before."""

    class PoisonMessages(FakeMessages):
        def stream(self, **kwargs):
            raise AssertionError("must not stream when no stream_callback is set")

    client = FakeClient([FakeResponse([text_block("done")], "end_turn")])
    client.messages = PoisonMessages([FakeResponse([text_block("done")], "end_turn")])
    agent = Agent(make_config(), make_registry(), client=client)

    state = agent.run("goal")

    assert state.status is RunStatus.COMPLETE


def test_streaming_call_still_retries_a_transient_error() -> None:
    chunks: list[str] = []
    sleeps: list[float] = []
    client = FakeClient(
        [
            _status_error(anthropic.RateLimitError, 429),
            FakeResponse([text_block("recovered")], "end_turn"),
        ]
    )
    agent = Agent(
        make_config(),
        make_registry(),
        client=client,
        stream_callback=chunks.append,
        sleep_fn=sleeps.append,
    )

    state = agent.run("goal")

    assert state.status is RunStatus.COMPLETE
    assert state.final_answer == "recovered"
    assert sleeps == [0.5]
    assert "".join(chunks) == "recovered"


def test_stream_callback_is_never_invoked_with_a_router_configured() -> None:
    """Streaming is only wired for the direct path; the router adapter
    interface has no streaming counterpart, so it never fires with one."""
    from agentmeshai.router import ModelRouter, ProviderSettings, RouterSettings

    chunks: list[str] = []
    adapter_calls: list[dict] = []

    class FakeAdapter:
        def call(self, **kwargs):
            adapter_calls.append(kwargs)
            return {
                "content": [{"type": "text", "text": "routed answer"}],
                "stop_reason": "end_turn",
                "stop_details": None,
                "model": "claude-sonnet-5",
                "usage": {"input_tokens": 10, "output_tokens": 5},
            }

    router = ModelRouter(
        RouterSettings(
            default_model="claude-sonnet-5",
            providers={"anthropic": ProviderSettings(name="anthropic")},
        ),
        adapter_factories={"anthropic": lambda p: FakeAdapter()},
    )
    agent = Agent(
        make_config(),
        make_registry(),
        client=FakeClient([]),
        router=router,
        stream_callback=chunks.append,
    )

    state = agent.run("goal")

    assert state.status is RunStatus.COMPLETE
    assert state.final_answer == "routed answer"
    assert chunks == []  # the callback was configured but never invoked
    assert len(adapter_calls) == 1


def test_stream_callback_is_never_invoked_during_replay(tmp_path) -> None:
    path, original = recorded_run(tmp_path)
    chunks: list[str] = []

    agent = Agent(
        make_config(), make_registry(), client=FakeClient([]), stream_callback=chunks.append
    )
    replayed = agent.run("find agents", replay_from=path)

    assert replayed.status is original.status is RunStatus.COMPLETE
    assert chunks == []
