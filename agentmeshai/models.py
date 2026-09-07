"""Core data models for agentmeshai.

These dataclasses define the shared vocabulary used across the registry,
agent, orchestrator, event log, and guardrails modules: tool contracts,
the append-only event stream, agent configuration, and run state.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional


@dataclass
class ToolSchema:
    """Describes a tool an agent may call.

    Attributes:
        name: Unique tool identifier used in tool-call payloads.
        description: Human/LLM-readable explanation of what the tool does.
        params: Mapping of parameter name to a JSON-schema-like description
            of that parameter (e.g. {"type": "string"}).
        required: Names of parameters that must be supplied on every call.
    """

    name: str
    description: str
    params: dict[str, Any]
    required: list[str]


@dataclass
class ToolResult:
    """The outcome of executing a single tool call.

    Attributes:
        tool_name: Name of the tool that was invoked.
        result: The value returned by the tool, if it succeeded.
        error: Error message describing the failure, if it failed.
        latency_ms: Wall-clock time the call took, in milliseconds.
    """

    tool_name: str
    result: Any
    error: Optional[str]
    latency_ms: float


class EventType(Enum):
    """The kinds of events that can appear in a run's event log."""

    LLM_CALL = "LLM_CALL"
    LLM_CALL_RETRY = "LLM_CALL_RETRY"
    TOOL_CALL = "TOOL_CALL"
    TOOL_RESULT = "TOOL_RESULT"
    CONTEXT_COMPRESSION = "CONTEXT_COMPRESSION"
    APPROVAL_REQUESTED = "APPROVAL_REQUESTED"
    APPROVAL_GRANTED = "APPROVAL_GRANTED"
    APPROVAL_DENIED = "APPROVAL_DENIED"
    PERMISSION_DENIED = "PERMISSION_DENIED"
    MODEL_REFUSED = "MODEL_REFUSED"
    AGENT_START = "AGENT_START"
    AGENT_COMPLETE = "AGENT_COMPLETE"
    AGENT_ERROR = "AGENT_ERROR"
    BUDGET_EXCEEDED = "BUDGET_EXCEEDED"
    INTERRUPTED = "INTERRUPTED"


@dataclass
class Event:
    """A single, immutable entry in a run's append-only event log.

    Events form the basis for deterministic replay: replaying a run means
    re-applying its event log rather than re-invoking non-deterministic
    calls.

    Attributes:
        type: The kind of event this is.
        agent_name: Name of the agent that produced the event.
        payload: Event-specific data (e.g. prompt, tool args, cost).
        id: Unique identifier for this event, auto-generated.
        timestamp: UTC time the event was created, auto-generated.
        parent_event_id: Optional id of the event that caused this one,
            used to reconstruct causal chains (e.g. a TOOL_RESULT's
            parent is the TOOL_CALL that produced it).
        run_id: Id of the run this event belongs to. Stamped by the
            event log on append when the log is bound to a run.
        seq: Monotonic sequence number within the event log, assigned on
            append. Defines the canonical ordering used for replay.
    """

    type: EventType
    agent_name: str
    payload: dict[str, Any]
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    parent_event_id: Optional[str] = None
    run_id: Optional[str] = None
    seq: Optional[int] = None


@dataclass
class AgentConfig:
    """Configuration for a single agent within an orchestration.

    Attributes:
        name: Unique name identifying the agent within a run.
        model: Identifier of the LLM backing the agent (e.g. an Anthropic
            model name).
        system_prompt: The system prompt used to instantiate the agent.
        max_steps: Maximum number of reasoning/tool-call steps the agent
            may take before it is halted.
        max_cost_usd: Hard ceiling on USD spend attributable to this
            agent before it is halted.
        max_wall_clock_seconds: Hard ceiling on wall-clock run time, in
            seconds, before the agent is halted.
        requires_approval_for: Names of tools that require an explicit
            approval gate before execution.
        model_override: Forces a specific model for this run when a
            :class:`~agentmeshai.router.ModelRouter` is configured on the
            agent, regardless of the router's own default. Ignored when no
            router is set — ``model`` alone decides the model in that case,
            exactly as before routing existed. ``None`` defers to the
            router's default.
    """

    name: str
    model: str
    system_prompt: str
    max_steps: int
    max_cost_usd: float
    max_wall_clock_seconds: float
    requires_approval_for: list[str]
    model_override: Optional[str] = None


class RunStatus(Enum):
    """The lifecycle states of an orchestration run."""

    RUNNING = "RUNNING"
    WAITING_APPROVAL = "WAITING_APPROVAL"
    COMPLETE = "COMPLETE"
    FAILED = "FAILED"
    BUDGET_EXCEEDED = "BUDGET_EXCEEDED"
    INTERRUPTED = "INTERRUPTED"


@dataclass
class RunState:
    """The full state of an orchestration run.

    Attributes:
        goal: The user-supplied objective the run is trying to achieve.
        status: Current lifecycle state of the run.
        run_id: Unique identifier for this run, auto-generated.
        events: Ordered, append-only log of everything that happened
            during the run.
        total_cost_usd: Running total of USD spend across all agents.
        final_answer: The run's final output, once status is COMPLETE.
        pending_message: Set only when ``status is RunStatus.INTERRUPTED``
            — the new message that interrupted this run (see
            ``Agent.run_turn``'s ``cancel_check``), for the caller to
            send as the next turn. ``None`` for every other status.
    """

    goal: str
    status: RunStatus
    run_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    events: list[Event] = field(default_factory=list)
    total_cost_usd: float = 0.0
    final_answer: Optional[str] = None
    pending_message: Optional[str] = None
