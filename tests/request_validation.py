"""Validates the request shapes the framework builds, without a network call.

The unit test suite runs entirely against a fake client that returns
whatever a test canned — it never checks that what `agent.py` *sent* was
something the real Messages API would accept. This module closes part of
that gap for free: every existing test that already goes through
`FakeMessages.create` gets its request checked against the Anthropic SDK's
own request types, plus a handful of hand-written rules for shapes the SDK's
types are too permissive to catch on their own (see the caveats below).

This is deliberately not a substitute for `tests/test_integration.py`. Two
different questions:

* Does the request agentmeshai builds match the *shape* the SDK's types
  describe? — this module, for free, on every test run.
* Does the real API actually *accept* it, and does agentmeshai handle what
  it sends back? — only a real call can answer that. `MessageCreateParamsNonStreaming`
  is loose about content-block unions (pydantic doesn't discriminate a
  `TypedDict` union without a `Literal` tag on every branch, so e.g. a
  `tool_use` block missing `input` validates cleanly) and about extra
  top-level keys. The hand-written checks below cover the specific gaps
  that matter for this codebase's known risk areas; they are not a general
  JSON Schema validator.
"""

from __future__ import annotations

from typing import Any

import pydantic
from anthropic.types.message_create_params import MessageCreateParamsNonStreaming

__all__ = ["RequestValidationError", "validate_request"]

_SDK_ADAPTER = pydantic.TypeAdapter(MessageCreateParamsNonStreaming)

_TOOL_USE_REQUIRED = {"id", "name", "input"}
_TOOL_RESULT_REQUIRED = {"tool_use_id", "content"}


class RequestValidationError(AssertionError):
    """A request agentmeshai built does not match the shape the SDK expects.

    Subclasses ``AssertionError`` so it reads as a test failure, not an
    unrelated crash, when raised from inside a fake client's ``create()``.
    """


def validate_request(kwargs: dict[str, Any]) -> None:
    """Check one ``messages.create(**kwargs)`` call before it is answered.

    Args:
        kwargs: The keyword arguments the framework passed to
            ``client.messages.create``.

    Raises:
        RequestValidationError: If the request does not match the shape the
            Anthropic SDK's own types describe, or violates one of the
            hand-written structural rules below.
    """
    try:
        _SDK_ADAPTER.validate_python(kwargs, strict=True)
    except pydantic.ValidationError as exc:
        raise RequestValidationError(
            f"Request does not match the Anthropic SDK's own request type "
            f"(MessageCreateParamsNonStreaming):\n{exc}"
        ) from exc

    for index, message in enumerate(kwargs.get("messages", [])):
        _validate_message(message, index)

    _validate_tool_pairing(kwargs.get("messages", []))


def _validate_message(message: dict[str, Any], index: int) -> None:
    """Rules the SDK's loose TypedDict union does not enforce on its own."""
    content = message.get("content")
    if isinstance(content, list) and len(content) == 0:
        # A structurally valid but empty content list — the SDK's type
        # accepts an `Iterable[...]` of any length, including zero, but the
        # API rejects an empty content array with a 400.
        raise RequestValidationError(
            f"messages[{index}] (role={message.get('role')!r}) has an empty "
            f"content list. The API rejects this — every message needs at "
            f"least one content block."
        )
    if not isinstance(content, list):
        return

    for block_index, block in enumerate(content):
        block_type = block.get("type")
        where = f"messages[{index}].content[{block_index}]"

        if block_type == "tool_use":
            missing = _TOOL_USE_REQUIRED - set(block)
            if missing:
                raise RequestValidationError(
                    f"{where} is a tool_use block missing {sorted(missing)}. "
                    f"The SDK's TypedDict union does not enforce this on its "
                    f"own, but the API does."
                )
        elif block_type == "tool_result":
            missing = _TOOL_RESULT_REQUIRED - set(block)
            if missing:
                raise RequestValidationError(
                    f"{where} is a tool_result block missing {sorted(missing)}."
                )


def _validate_tool_pairing(messages: list[dict[str, Any]]) -> None:
    """Every tool_use in a turn must be answered in the very next turn.

    The API requires each `tool_use.id` from an assistant turn to have
    exactly one matching `tool_result.tool_use_id` in the following user
    turn — no fewer (an unanswered call), no more (a result with nothing to
    answer), and not deferred to a later turn.
    """
    for index, message in enumerate(messages):
        if message.get("role") != "assistant":
            continue
        content = message.get("content")
        if not isinstance(content, list):
            continue

        tool_use_ids = [
            block["id"] for block in content if block.get("type") == "tool_use"
        ]
        if not tool_use_ids:
            continue

        if index + 1 >= len(messages):
            raise RequestValidationError(
                f"messages[{index}] (assistant) requests tool_use "
                f"{tool_use_ids}, but there is no following turn with their "
                f"results."
            )

        next_message = messages[index + 1]
        next_content = next_message.get("content")
        result_ids = (
            [
                block["tool_use_id"]
                for block in next_content
                if isinstance(block, dict) and block.get("type") == "tool_result"
            ]
            if isinstance(next_content, list)
            else []
        )

        missing = set(tool_use_ids) - set(result_ids)
        if missing:
            raise RequestValidationError(
                f"messages[{index}] (assistant) requests tool_use "
                f"{tool_use_ids}, but messages[{index + 1}] "
                f"(role={next_message.get('role')!r}) is missing tool_result "
                f"for {sorted(missing)}. Every tool_use must be answered in "
                f"the immediately following turn."
            )

        extra = set(result_ids) - set(tool_use_ids)
        if extra:
            raise RequestValidationError(
                f"messages[{index + 1}] has tool_result(s) for {sorted(extra)}, "
                f"which no tool_use in messages[{index}] requested."
            )
