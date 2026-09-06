"""Step 2: the context optimizer wired into the agent loop.

Covers every requirement from the build sequence: tool results are
compressed before they reach the model, the optimizer is a per-run
opt-in (never hardcoded on), one JSONL metrics line is written per tool
call, and neither the approval gate nor replay breaks — including the
harder case of a run recorded with the optimizer on replaying with zero
live calls, not just zero live *model* calls.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from agentmeshai.agent import Agent
from agentmeshai.context_compression import ContextOptimizer
from agentmeshai.event_log import ReplayMismatchError
from agentmeshai.models import EventType, RunStatus, ToolSchema
from agentmeshai.registry import ToolRegistry
from context_optimizer.classifier import count_tokens
from tests.test_agent import (
    FakeClient,
    FakeResponse,
    make_config,
    text_block,
    tool_use_block,
)

FIXTURES = Path(__file__).parent / "fixtures"
LARGE_PYTEST_OUTPUT = (FIXTURES / "pytest_output_large.txt").read_text()

# Long enough to cross the 500-token compression threshold, but matching
# none of the pytest/stacktrace classifier patterns — exercises the
# "unknown" / LLM-fallback path.
LARGE_UNKNOWN_OUTPUT = "\n".join(
    f"downloading dependency-package-{i} from the index, verifying checksum, "
    f"unpacking archive contents into the build cache directory"
    for i in range(120)
)


def make_registry_with_test_runner() -> ToolRegistry:
    """A registry with one tool that returns a large, compressible result."""
    registry = ToolRegistry()

    def run_tests() -> str:
        return LARGE_PYTEST_OUTPUT

    registry.register(
        ToolSchema(
            name="run_tests",
            description="Run the test suite.",
            params={},
            required=[],
        ),
        run_tests,
    )
    return registry


def make_registry_with_unknown_tool() -> ToolRegistry:
    registry = ToolRegistry()

    def slow_download() -> str:
        return LARGE_UNKNOWN_OUTPUT

    registry.register(
        ToolSchema(
            name="slow_download",
            description="Run a long download.",
            params={},
            required=[],
        ),
        slow_download,
    )
    return registry


def two_turn_responses() -> list:
    """One tool_use turn, then a final answer — reused for on/off comparisons."""
    return [
        FakeResponse([tool_use_block("tu_1", "run_tests", {})], "tool_use"),
        FakeResponse([text_block("All good.")], "end_turn"),
    ]


def _tool_result_content(calls: list[dict], tool_use_id: str) -> Any:
    """Pull a tool_result block's content out of a fake client's recorded calls."""
    for call in calls:
        for message in call["messages"]:
            content = message.get("content")
            if not isinstance(content, list):
                continue
            for block in content:
                if (
                    isinstance(block, dict)
                    and block.get("type") == "tool_result"
                    and block.get("tool_use_id") == tool_use_id
                ):
                    return block["content"]
    raise AssertionError(f"No tool_result for {tool_use_id!r} in recorded calls.")


# ---------------------------------------------------------------------------
# Requirement 1: every tool result passes through compression before the model
# ---------------------------------------------------------------------------


def test_large_tool_result_is_compressed_before_reaching_the_model(tmp_path) -> None:
    metrics_path = tmp_path / "metrics.jsonl"
    client = FakeClient(two_turn_responses())
    optimizer = ContextOptimizer(metrics_path=metrics_path)
    agent = Agent(
        make_config(),
        make_registry_with_test_runner(),
        client=client,
        context_optimizer=optimizer,
    )

    state = agent.run("run the suite")

    assert state.status is RunStatus.COMPLETE
    sent = _tool_result_content(client.messages.calls, "tu_1")
    assert sent != LARGE_PYTEST_OUTPUT
    assert len(sent) < len(LARGE_PYTEST_OUTPUT)
    # The rule-based pytest compressor preserves the assertion verbatim.
    assert "AssertionError" in sent


def test_small_tool_result_passes_through_untouched(tmp_path) -> None:
    registry = ToolRegistry()
    registry.register(
        ToolSchema(name="ping", description="Ping.", params={}, required=[]),
        lambda: "pong",
    )
    client = FakeClient(
        [
            FakeResponse([tool_use_block("tu_1", "ping", {})], "tool_use"),
            FakeResponse([text_block("done")], "end_turn"),
        ]
    )
    agent = Agent(
        make_config(),
        registry,
        client=client,
        context_optimizer=ContextOptimizer(metrics_path=tmp_path / "metrics.jsonl"),
    )

    agent.run("ping")

    assert _tool_result_content(client.messages.calls, "tu_1") == "pong"


# ---------------------------------------------------------------------------
# Requirement 2: toggleable per run, never hardcoded on
# ---------------------------------------------------------------------------


def test_omitting_context_optimizer_leaves_tool_results_untouched(tmp_path) -> None:
    client = FakeClient(two_turn_responses())
    agent = Agent(make_config(), make_registry_with_test_runner(), client=client)

    agent.run("run the suite")

    assert _tool_result_content(client.messages.calls, "tu_1") == LARGE_PYTEST_OUTPUT


def test_same_task_on_vs_off_same_outcome_and_tool_sequence_fewer_tokens(
    tmp_path,
) -> None:
    """The exact comparison the build sequence asks for."""
    off_agent = Agent(
        make_config(), make_registry_with_test_runner(), client=FakeClient(two_turn_responses())
    )
    on_agent = Agent(
        make_config(),
        make_registry_with_test_runner(),
        client=FakeClient(two_turn_responses()),
        context_optimizer=ContextOptimizer(metrics_path=tmp_path / "metrics.jsonl"),
    )

    off_state = off_agent.run("run the suite")
    on_state = on_agent.run("run the suite")

    # Outcome equivalent.
    assert off_state.status is on_state.status is RunStatus.COMPLETE
    assert off_state.final_answer == on_state.final_answer == "All good."

    # Tool-call sequence equivalent.
    def tool_calls(state):
        return [
            (event.payload["tool_name"], event.payload["params"])
            for event in state.events
            if event.type is EventType.TOOL_CALL
        ]

    assert tool_calls(off_state) == tool_calls(on_state)

    # Fewer tokens on the on-run's request to the model.
    off_sent = _tool_result_content(off_agent.client.messages.calls, "tu_1")
    on_sent = _tool_result_content(on_agent.client.messages.calls, "tu_1")
    assert count_tokens(on_sent) < count_tokens(off_sent)


# ---------------------------------------------------------------------------
# Requirement 3: one JSONL metrics line per tool call
# ---------------------------------------------------------------------------


def test_metrics_file_gets_one_line_naming_tokens_and_tool(tmp_path) -> None:
    metrics_path = tmp_path / "metrics.jsonl"
    agent = Agent(
        make_config(),
        make_registry_with_test_runner(),
        client=FakeClient(two_turn_responses()),
        context_optimizer=ContextOptimizer(metrics_path=metrics_path),
    )

    agent.run("run the suite")

    lines = metrics_path.read_text().splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["tool_name"] == "run_tests"
    assert record["log_type"] == "pytest"
    assert record["compressed"] is True
    assert record["tokens_after"] < record["tokens_before"]
    assert record["run_id"]


def test_metrics_file_omitted_when_no_path_given() -> None:
    agent = Agent(
        make_config(),
        make_registry_with_test_runner(),
        client=FakeClient(two_turn_responses()),
        context_optimizer=ContextOptimizer(),  # metrics_path defaults to None
    )

    # Must not raise for lack of a metrics file to write to.
    state = agent.run("run the suite")
    assert state.status is RunStatus.COMPLETE


# ---------------------------------------------------------------------------
# Requirement 4a: the approval gate is unaffected
# ---------------------------------------------------------------------------


def test_approval_gate_still_pauses_and_compression_applies_after_resume(
    tmp_path,
) -> None:
    registry = make_registry_with_test_runner()
    config = make_config(requires_approval_for=["run_tests"])
    client = FakeClient(two_turn_responses())
    optimizer = ContextOptimizer(metrics_path=tmp_path / "metrics.jsonl")
    agent = Agent(config, registry, client=client, context_optimizer=optimizer)

    paused = agent.run("run the suite")
    assert paused.status is RunStatus.WAITING_APPROVAL

    resumed = agent.resume(paused, approved=True)
    assert resumed.status is RunStatus.COMPLETE

    sent = _tool_result_content(client.messages.calls, "tu_1")
    assert sent != LARGE_PYTEST_OUTPUT
    assert len(sent) < len(LARGE_PYTEST_OUTPUT)


# ---------------------------------------------------------------------------
# Requirement 4b: replay works whether the recording had the optimizer on or off
# ---------------------------------------------------------------------------


def test_replay_of_an_optimizer_off_recording_still_works(tmp_path) -> None:
    path = tmp_path / "run.jsonl"
    agent = Agent(
        make_config(),
        make_registry_with_test_runner(),
        client=FakeClient(two_turn_responses()),
        event_log_path=path,
    )
    original = agent.run("run the suite")

    replay_agent = Agent(
        make_config(), make_registry_with_test_runner(), client=FakeClient([])
    )
    replayed = replay_agent.run("run the suite", replay_from=path)

    assert replayed.status is RunStatus.COMPLETE
    assert replayed.final_answer == original.final_answer


def test_replay_of_an_optimizer_on_recording_makes_zero_live_calls(tmp_path) -> None:
    """The harder case: the recording used the LLM-fallback compression path.

    Replaying it must reproduce the exact same compressed text without a
    single live call — neither to the model (as already guaranteed
    elsewhere) nor to the optimizer's own fallback model. `FakeClient([])`
    for both the agent and the optimizer proves it: either one making a
    real call would raise for having no canned response left.
    """
    path = tmp_path / "run.jsonl"
    fallback_response = FakeResponse(
        [text_block("Downloaded 120 packages; nothing else of note.")],
        "end_turn",
    )
    recording_optimizer = ContextOptimizer(
        metrics_path=tmp_path / "metrics.jsonl",
        client=FakeClient([fallback_response]),
    )
    recording_agent = Agent(
        make_config(),
        make_registry_with_unknown_tool(),
        client=FakeClient(
            [
                FakeResponse([tool_use_block("tu_1", "slow_download", {})], "tool_use"),
                FakeResponse([text_block("Done.")], "end_turn"),
            ]
        ),
        context_optimizer=recording_optimizer,
        event_log_path=path,
    )
    original = recording_agent.run("download dependencies")
    assert original.status is RunStatus.COMPLETE
    # The fallback compressor's canned response was actually consumed —
    # this run's compressed text came from a real (fake) LLM call.
    assert len(recording_optimizer.client.messages.calls) == 1

    # Zero live calls this time: neither the agent's client nor the
    # optimizer's has any canned responses left to serve — either one
    # being called for real would raise.
    replay_optimizer = ContextOptimizer(
        metrics_path=tmp_path / "replay_metrics.jsonl",
        client=FakeClient([]),
    )
    replay_agent = Agent(
        make_config(),
        make_registry_with_unknown_tool(),
        client=FakeClient([]),
        context_optimizer=replay_optimizer,
    )
    replayed = replay_agent.run("download dependencies", replay_from=path)

    # Success here (rather than ReplayMismatchError on the second LLM_CALL)
    # is itself proof the exact original compressed text was reproduced:
    # that text is part of what gets hashed to look up the next request,
    # so any difference would have diverged the replay.
    assert replayed.status is RunStatus.COMPLETE
    assert replayed.final_answer == original.final_answer
    assert replay_agent.client.messages.calls == []
    assert replay_optimizer.client.messages.calls == []


def test_replaying_an_optimizer_off_recording_with_optimizer_on_diverges(
    tmp_path,
) -> None:
    """Turning the optimizer on for a replay of a run recorded without it
    is a genuine divergence, not something to silently paper over — there
    is no CONTEXT_COMPRESSION event in the recording to serve back."""
    path = tmp_path / "run.jsonl"
    Agent(
        make_config(),
        make_registry_with_test_runner(),
        client=FakeClient(two_turn_responses()),
        event_log_path=path,
    ).run("run the suite")

    replay_agent = Agent(
        make_config(),
        make_registry_with_test_runner(),
        client=FakeClient([]),
        context_optimizer=ContextOptimizer(metrics_path=tmp_path / "metrics.jsonl"),
    )

    with pytest.raises(ReplayMismatchError):
        replay_agent.run("run the suite", replay_from=path)
