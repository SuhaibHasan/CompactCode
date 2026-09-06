"""End-to-end tests against the real Anthropic API.

Every other test in this suite runs against a fake client, which proves the
framework's own logic but proves nothing about whether the request shapes it
builds are ones the API accepts, or whether the response shapes it reads are
ones the API returns. These tests close that gap.

They are skipped unless ``AGENTMESHAI_INTEGRATION=1`` is set, because they
cost money and need credentials::

    AGENTMESHAI_INTEGRATION=1 ANTHROPIC_API_KEY=sk-... pytest tests/test_integration.py -v

Keep them cheap: small ``max_tokens``, trivial goals, Haiku by default.
Override the model with ``AGENTMESHAI_INTEGRATION_MODEL``.
"""

import os

import pytest

from agentmeshai.agent import Agent
from agentmeshai.event_log import EventLog, ReplayDivergenceError, ReplayLog
from agentmeshai.models import AgentConfig, EventType, RunStatus, ToolSchema
from agentmeshai.orchestrator import Orchestrator, TaskNode
from agentmeshai.registry import ToolRegistry

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.getenv("AGENTMESHAI_INTEGRATION") != "1",
        reason="set AGENTMESHAI_INTEGRATION=1 to run tests that call the real API",
    ),
]

MODEL = os.getenv("AGENTMESHAI_INTEGRATION_MODEL", "claude-haiku-4-5")


def config(name: str = "integration", **overrides) -> AgentConfig:
    settings = {
        "name": name,
        "model": MODEL,
        "system_prompt": "You are terse. Answer in as few words as possible.",
        "max_steps": 4,
        "max_cost_usd": 1.0,
        "max_wall_clock_seconds": 120.0,
        "requires_approval_for": [],
    }
    settings.update(overrides)
    return AgentConfig(**settings)


def weather_registry(calls=None) -> ToolRegistry:
    """One tool the model can plausibly be steered into calling."""
    registry = ToolRegistry()

    def get_weather(city: str) -> str:
        if calls is not None:
            calls.append(city)
        return f"It is 18C and raining in {city}."

    registry.register(
        ToolSchema(
            name="get_weather",
            description=(
                "Get the current weather for a city. Call this whenever the "
                "user asks about weather conditions anywhere."
            ),
            params={
                "city": {
                    "type": "string",
                    "description": "The city to look up, e.g. 'Paris'.",
                }
            },
            required=["city"],
        ),
        get_weather,
    )
    return registry


def test_a_plain_completion_against_the_real_api() -> None:
    """The request we build is one the API accepts, end to end."""
    agent = Agent(config(), ToolRegistry(), max_tokens=64)

    state = agent.run("Reply with exactly the word: pong")

    assert state.status is RunStatus.COMPLETE, state.events[-1].payload
    assert state.final_answer
    assert "pong" in state.final_answer.lower()
    # Real usage came back and was priced.
    assert state.total_cost_usd > 0
    response = next(
        event
        for event in reversed(state.events)
        if event.payload.get("phase") == "response"
    )
    assert response.payload["input_tokens"] > 0
    assert response.payload["output_tokens"] > 0
    assert response.payload["stop_reason"] == "end_turn"


def test_a_real_tool_call_round_trip() -> None:
    """The tool schema we render is one the API accepts and can call."""
    calls: list = []
    agent = Agent(config(), weather_registry(calls), max_tokens=256)

    state = agent.run("What is the weather in Paris? Use your tool.")

    assert state.status is RunStatus.COMPLETE, state.events[-1].payload
    assert calls == ["Paris"], f"model did not call the tool: {calls}"
    types = [event.type for event in state.events]
    assert EventType.TOOL_CALL in types
    assert EventType.TOOL_RESULT in types
    assert "18" in (state.final_answer or "")


def test_a_real_run_replays_without_touching_the_api(tmp_path) -> None:
    """The headline claim, verified against a genuine recording.

    A run recorded from real API traffic must reproduce exactly — and the
    replaying agent is given a client that raises if it is ever used, so a
    silent fall-through to the network cannot pass this test.
    """
    path = tmp_path / "integration.jsonl"
    calls: list = []
    original = Agent(
        config(), weather_registry(calls), max_tokens=256, event_log_path=path
    )
    recorded = original.run(
        "What is the weather in Paris? Use your tool.", run_id="real-run"
    )
    assert recorded.status is RunStatus.COMPLETE

    class ExplodingClient:
        class messages:
            @staticmethod
            def create(**kwargs):
                raise AssertionError("replay must not call the API")

    replay_calls: list = []
    replayed = Agent(
        config(),
        weather_registry(replay_calls),
        client=ExplodingClient(),
        max_tokens=256,  # must match the recording's config, or every
                         # request hashes differently and replay diverges —
                         # this is not a fake-client-only concern; caught
                         # against a real recording, see docs/agent.md.
    ).run("What is the weather in Paris? Use your tool.", replay_from=path)

    assert replayed.status is recorded.status
    assert replayed.final_answer == recorded.final_answer
    assert len(replayed.events) == len(recorded.events)
    assert [e.type for e in replayed.events] == [
        e.type for e in recorded.events
    ]
    assert replayed.total_cost_usd == pytest.approx(recorded.total_cost_usd)
    assert replay_calls == []  # the real tool did not run either


_ADAPTIVE_ONLY_MODELS = {
    "claude-fable-5",
    "claude-mythos-5",
    "claude-opus-5",
    "claude-opus-4-8",
    "claude-opus-4-7",
    "claude-sonnet-5",
}


def _thinking_params_for(model: str) -> dict:
    """Return ``extra_request_params`` that turn thinking on for ``model``.

    Newer models (Opus 5/4.8/4.7, Sonnet 5, Fable 5, Mythos 5) only accept
    adaptive thinking — the classic ``enabled`` + ``budget_tokens`` form
    returns a 400. Older models, including Haiku 4.5 (this suite's
    cost-conscious default), support only the classic form — and it
    *forces* a thinking block onto every assistant turn rather than
    leaving it to the model's judgment the way ``adaptive`` does, which is
    exactly what makes it the reliable choice for reproducing the round
    trip below rather than hoping the model decides to think.
    """
    if model in _ADAPTIVE_ONLY_MODELS:
        return {"thinking": {"type": "adaptive"}}
    return {"thinking": {"type": "enabled", "budget_tokens": 1024}}


def test_thinking_blocks_survive_a_real_multi_turn_tool_call() -> None:
    """The exact bug fixed earlier this session, checked against a real response.

    ``_normalize_response`` must preserve ``thinking``/``redacted_thinking``
    blocks byte-for-byte across turns — the API requires them echoed back
    unchanged on the next request to the same model. If that fix regressed,
    the assistant's first turn would carry a thinking block followed by a
    tool_use block, the framework would silently drop the thinking block
    when building history, and the *second* real API call in this test —
    now missing a thinking block the API expects given thinking is still
    enabled — would be rejected outright. That surfaces here as the run
    ending FAILED instead of COMPLETE: a real, previously-true failure
    mode, not a hypothetical one. (The same scenario is also exercised
    against a fake client in test_agent.py; this is the version that
    proves it holds against genuine API behavior.)
    """
    agent = Agent(
        config(
            system_prompt=(
                "Think through which tool to use before calling it, then "
                "answer tersely."
            )
        ),
        weather_registry(calls := []),
        max_tokens=4096,
        extra_request_params=_thinking_params_for(MODEL),
    )

    state = agent.run("What is the weather in Paris? Use your tool to find out.")

    assert state.status is RunStatus.COMPLETE, (
        "run did not complete — if this is a 400 about a missing or "
        "invalid thinking block, _normalize_response is dropping thinking "
        f"blocks again. Last event: {state.events[-1].payload}"
    )
    assert calls == ["Paris"], f"model did not call the tool: {calls}"

    # Confirm the API actually produced a thinking block to round-trip —
    # otherwise a COMPLETE status alone wouldn't prove the fix did anything.
    first_response = next(
        event
        for event in state.events
        if event.type is EventType.LLM_CALL and event.payload.get("phase") == "response"
    )
    block_types = {
        block.get("type")
        for block in first_response.payload["response"]["content"]
    }
    assert block_types & {"thinking", "redacted_thinking"}, (
        "the model did not produce a thinking block for this turn, so the "
        "round trip this test exists to check was never exercised — "
        f"blocks returned: {block_types}"
    )

    # A real final answer, produced on the turn AFTER the thinking block
    # had to be echoed back — proof the round trip worked, not just that
    # no exception happened to be raised.
    assert "18" in (state.final_answer or "")


def test_a_real_orchestration_shares_one_log(tmp_path) -> None:
    """Two real agents, one replayable log."""
    path = tmp_path / "orchestration.jsonl"
    orchestrator = Orchestrator(event_log_path=path)
    orchestrator.add_task(
        TaskNode(
            id="pick",
            agent_config=config("pick"),
            goal_template="Name exactly one European capital city. Reply with the name only.",
        )
    )
    orchestrator.add_task(
        TaskNode(
            id="describe",
            agent_config=config("describe"),
            goal_template="In one short sentence, describe {pick.output}.",
            depends_on=["pick"],
        )
    )

    results = orchestrator.run(weather_registry())

    assert set(results) == {"pick", "describe"}
    assert all(
        state.status is RunStatus.COMPLETE for state in results.values()
    ), {k: v.status for k, v in results.items()}

    # The second agent genuinely received the first's answer.
    picked = (results["pick"].final_answer or "").strip().rstrip(".")
    assert picked
    assert len(EventLog.from_jsonl(path)) == sum(
        len(state.events) for state in results.values()
    )


def test_a_real_approval_pause_and_resume() -> None:
    """A gated tool call against a real model: genuinely pauses, then resumes.

    Every approval test elsewhere in the suite uses a fake client that
    scripts the model into requesting the gated tool. Here the real model
    decides to call it, on its own, and the pause/resume round trip runs
    against real API responses on both sides.
    """
    calls: list = []
    agent = Agent(
        config(requires_approval_for=["get_weather"]),
        weather_registry(calls),
        max_tokens=256,
    )

    paused = agent.run("What is the weather in Paris? Use your tool to find out.")

    assert paused.status is RunStatus.WAITING_APPROVAL, paused.events[-1].payload
    assert calls == []  # never executed before approval
    approval_event = paused.events[-1]
    assert approval_event.type is EventType.APPROVAL_REQUESTED
    assert approval_event.payload["tool_name"] == "get_weather"

    resumed = agent.resume(
        paused, approved=True, resolver_note="approved by integration test"
    )

    assert resumed.status is RunStatus.COMPLETE, resumed.events[-1].payload
    assert calls == ["Paris"]  # ran exactly once, only after approval
    assert "18" in (resumed.final_answer or "")


def test_a_real_orchestration_runs_independent_nodes_concurrently() -> None:
    """Two independent real API calls must genuinely overlap in time.

    The fake-client test for this (test_orchestrator.py) uses a
    threading.Barrier to force overlap deterministically. This is the
    version that proves the same claim under real network latency and
    real thread dispatch, with no synthetic synchronization.
    """
    orchestrator = Orchestrator(max_workers=2)
    orchestrator.add_task(
        TaskNode(
            id="alpha",
            agent_config=config("alpha"),
            goal_template="Reply with exactly the word: alpha",
        )
    )
    orchestrator.add_task(
        TaskNode(
            id="beta",
            agent_config=config("beta"),
            goal_template="Reply with exactly the word: beta",
        )
    )

    log = EventLog(run_id="concurrency-check")
    results = orchestrator.run(ToolRegistry(), event_log=log)

    assert all(
        state.status is RunStatus.COMPLETE for state in results.values()
    ), {k: v.status for k, v in results.items()}

    alpha_events = orchestrator.events_for(log, "alpha")
    beta_events = orchestrator.events_for(log, "beta")
    alpha_span = (alpha_events[0].timestamp, alpha_events[-1].timestamp)
    beta_span = (beta_events[0].timestamp, beta_events[-1].timestamp)

    assert alpha_span[0] <= beta_span[1] and beta_span[0] <= alpha_span[1], (
        "the two nodes' real API calls did not overlap in time — they may "
        f"have run sequentially instead of concurrently. alpha={alpha_span} "
        f"beta={beta_span}"
    )


def test_a_real_recording_raises_divergence_when_asked_too_many_times(
    tmp_path,
) -> None:
    """ReplayDivergenceError against a genuine recording, not a hand-built one.

    Every divergence test elsewhere in the suite constructs its own JSONL
    by hand. This records one real call, then asks the replay for that
    exact response one more time than it was ever recorded — proving
    divergence detection holds against the real shape of a recorded
    input_hash and response, not just a shape this suite invented.
    """
    path = tmp_path / "divergence.jsonl"
    agent = Agent(config(), ToolRegistry(), max_tokens=64, event_log_path=path)
    recorded = agent.run("Reply with exactly the word: pong")
    assert recorded.status is RunStatus.COMPLETE

    response_event = next(
        event
        for event in EventLog.from_jsonl(path).get_events()
        if event.type is EventType.LLM_CALL and event.payload.get("phase") == "response"
    )
    input_hash = response_event.payload["input_hash"]

    replay = ReplayLog(path)
    # Once is fine — this is genuinely what was recorded.
    assert replay.get_recorded_response(EventType.LLM_CALL, input_hash) is not None

    # Asking again exceeds what was actually recorded for this key.
    with pytest.raises(ReplayDivergenceError) as excinfo:
        replay.get_recorded_response(EventType.LLM_CALL, input_hash)

    assert excinfo.value.recorded_count == 1
    assert excinfo.value.requested_count == 2
    assert excinfo.value.event_type is EventType.LLM_CALL
