"""Basic construction tests for agentmeshai's core dataclasses."""

from datetime import datetime

from agentmeshai.models import (
    AgentConfig,
    Event,
    EventType,
    RunState,
    RunStatus,
    ToolResult,
    ToolSchema,
)


def test_tool_schema_construction() -> None:
    schema = ToolSchema(
        name="search_web",
        description="Search the web for a query.",
        params={"query": {"type": "string"}},
        required=["query"],
    )
    assert schema.name == "search_web"
    assert schema.description == "Search the web for a query."
    assert schema.params == {"query": {"type": "string"}}
    assert schema.required == ["query"]


def test_tool_result_success() -> None:
    result = ToolResult(
        tool_name="search_web",
        result={"hits": []},
        error=None,
        latency_ms=42.5,
    )
    assert result.tool_name == "search_web"
    assert result.result == {"hits": []}
    assert result.error is None
    assert result.latency_ms == 42.5


def test_tool_result_failure() -> None:
    result = ToolResult(
        tool_name="search_web",
        result=None,
        error="timeout",
        latency_ms=1000.0,
    )
    assert result.error == "timeout"
    assert result.result is None


def test_event_type_members() -> None:
    expected = {
        "LLM_CALL",
        "LLM_CALL_RETRY",
        "TOOL_CALL",
        "TOOL_RESULT",
        "CONTEXT_COMPRESSION",
        "APPROVAL_REQUESTED",
        "APPROVAL_GRANTED",
        "APPROVAL_DENIED",
        "PERMISSION_DENIED",
        "MODEL_REFUSED",
        "AGENT_START",
        "AGENT_COMPLETE",
        "AGENT_ERROR",
        "BUDGET_EXCEEDED",
        "INTERRUPTED",
    }
    assert {member.value for member in EventType} == expected


def test_event_construction_and_defaults() -> None:
    event = Event(
        type=EventType.AGENT_START,
        agent_name="researcher",
        payload={"goal": "find the answer"},
    )
    assert event.type is EventType.AGENT_START
    assert event.agent_name == "researcher"
    assert event.payload == {"goal": "find the answer"}
    assert isinstance(event.id, str) and event.id
    assert isinstance(event.timestamp, datetime)
    assert event.parent_event_id is None


def test_event_with_parent() -> None:
    parent = Event(type=EventType.TOOL_CALL, agent_name="researcher", payload={})
    child = Event(
        type=EventType.TOOL_RESULT,
        agent_name="researcher",
        payload={},
        parent_event_id=parent.id,
    )
    assert child.parent_event_id == parent.id
    assert child.id != parent.id


def test_agent_config_construction() -> None:
    config = AgentConfig(
        name="researcher",
        model="claude-sonnet-5",
        system_prompt="You are a diligent researcher.",
        max_steps=10,
        max_cost_usd=1.50,
        max_wall_clock_seconds=300.0,
        requires_approval_for=["send_email", "delete_file"],
    )
    assert config.name == "researcher"
    assert config.model == "claude-sonnet-5"
    assert config.max_steps == 10
    assert config.max_cost_usd == 1.50
    assert config.max_wall_clock_seconds == 300.0
    assert config.requires_approval_for == ["send_email", "delete_file"]


def test_run_state_defaults() -> None:
    run = RunState(goal="Summarize the quarterly report", status=RunStatus.RUNNING)
    assert run.goal == "Summarize the quarterly report"
    assert run.status is RunStatus.RUNNING
    assert isinstance(run.run_id, str) and run.run_id
    assert run.events == []
    assert run.total_cost_usd == 0.0
    assert run.final_answer is None


def test_run_state_with_events_and_answer() -> None:
    event = Event(type=EventType.AGENT_COMPLETE, agent_name="researcher", payload={})
    run = RunState(
        goal="Summarize the quarterly report",
        status=RunStatus.COMPLETE,
        events=[event],
        total_cost_usd=0.23,
        final_answer="Revenue grew 12% quarter over quarter.",
    )
    assert run.events == [event]
    assert run.total_cost_usd == 0.23
    assert run.final_answer == "Revenue grew 12% quarter over quarter."


def test_run_status_members() -> None:
    expected = {
        "RUNNING",
        "WAITING_APPROVAL",
        "COMPLETE",
        "FAILED",
        "BUDGET_EXCEEDED",
        "INTERRUPTED",
    }
    assert {member.value for member in RunStatus} == expected
