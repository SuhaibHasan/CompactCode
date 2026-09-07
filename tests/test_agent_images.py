"""Tests for how the agent loop renders an image-shaped tool result
(``read_image``'s result shape — see ``agentmeshai.tools.image``) as a
real ``image`` content block instead of stringified JSON, and how that
interacts with context compression and replay.

No real API call: FakeClient/FakeResponse throughout, and every request
built here is checked by ``tests/request_validation.py`` (wired into
``FakeMessages.create`` — see ``tests/test_agent.py``) against the real
Anthropic SDK's own request types, so a malformed image content block
would fail loudly rather than silently passing.
"""

from __future__ import annotations

from typing import Optional

from agentmeshai.agent import Agent
from agentmeshai.context_compression import ContextOptimizer
from agentmeshai.models import EventType, RunStatus, ToolSchema
from agentmeshai.registry import ToolRegistry
from tests.test_agent import FakeClient, FakeResponse, make_config, text_block, tool_use_block

_IMAGE_RESULT = {
    "type": "image",
    "media_type": "image/png",
    "data": "aGVsbG8=",  # arbitrary base64 -- content doesn't matter for these tests
}

_EXPECTED_IMAGE_BLOCK = {
    "type": "image",
    "source": {
        "type": "base64",
        "media_type": "image/png",
        "data": "aGVsbG8=",
    },
}


def _registry_with_image_tool(calls: Optional[list] = None) -> ToolRegistry:
    registry = ToolRegistry()

    def read_image(path: str) -> dict:
        if calls is not None:
            calls.append(("read_image", path))
        return dict(_IMAGE_RESULT)

    registry.register(
        ToolSchema(
            name="read_image",
            description="Read an image.",
            params={"path": {"type": "string"}},
            required=["path"],
        ),
        read_image,
    )
    return registry


def _image_call_client() -> FakeClient:
    return FakeClient(
        [
            FakeResponse(
                [tool_use_block("tu_1", "read_image", {"path": "shot.png"})],
                "tool_use",
            ),
            FakeResponse([text_block("I see a screenshot.")], "end_turn"),
        ]
    )


def test_an_image_tool_result_becomes_a_real_image_content_block() -> None:
    client = _image_call_client()
    agent = Agent(make_config(), _registry_with_image_tool(), client=client)

    state = agent.run("what's in shot.png?")

    assert state.status is RunStatus.COMPLETE
    second_request = client.messages.calls[1]
    tool_result_block = second_request["messages"][-1]["content"][0]
    assert tool_result_block["type"] == "tool_result"
    assert tool_result_block["is_error"] is False
    assert tool_result_block["content"] == [_EXPECTED_IMAGE_BLOCK]


def test_an_image_tool_result_is_logged_as_the_raw_dict_not_the_rendered_block() -> None:
    agent = Agent(make_config(), _registry_with_image_tool(), client=_image_call_client())

    state = agent.run("look at shot.png")

    result_event = next(e for e in state.events if e.type is EventType.TOOL_RESULT)
    # The event log keeps the tool's own plain-dict result -- the
    # `[{"type": "image", "source": {...}}]` API shape is a rendering
    # decision made only when building the next request, not what gets
    # recorded.
    assert result_event.payload["response"]["result"] == _IMAGE_RESULT


def test_context_optimizer_skips_compressing_an_image_result(tmp_path) -> None:
    optimizer = ContextOptimizer(metrics_path=tmp_path / "metrics.jsonl")
    agent = Agent(
        make_config(),
        _registry_with_image_tool(),
        client=_image_call_client(),
        context_optimizer=optimizer,
    )

    state = agent.run("look at shot.png")

    assert not any(e.type is EventType.CONTEXT_COMPRESSION for e in state.events)
    assert not (tmp_path / "metrics.jsonl").exists()  # nothing was ever compressed


def test_replaying_a_run_with_an_image_tool_call_renders_correctly(tmp_path) -> None:
    """Replay never calls the client at all (the recorded response is
    served back directly — see `Agent._call_model`), so there is no
    request to inspect here the way the live-run tests above do. What
    this proves instead: replay still *builds* the second request (to
    compute `input_hash` and look up its recorded response) by running
    the exact same `_process_blocks`/`_tool_result_block` rendering path
    a live run does. If that rendering produced anything different from
    the original recording — the image block malformed, or silently
    turned back into stringified JSON — the hash would not match what
    was recorded, and `ReplayMismatchError` would raise instead of the
    run completing.
    """
    path = tmp_path / "run.jsonl"
    original_agent = Agent(
        make_config(),
        _registry_with_image_tool(),
        client=_image_call_client(),
        event_log_path=path,
    )
    original = original_agent.run("what's in shot.png?", run_id="run-original")
    assert original.status is RunStatus.COMPLETE

    calls: list = []
    replay_agent = Agent(make_config(), _registry_with_image_tool(calls), client=FakeClient([]))

    replayed = replay_agent.run("what's in shot.png?", replay_from=path)

    assert replayed.status is RunStatus.COMPLETE
    assert replayed.final_answer == original.final_answer
    assert calls == []  # served from the recording -- the real tool never ran
