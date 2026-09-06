"""Places Anthropic prompt-cache `cache_control` breakpoints on the stable
(unchanging) prefix of a message list, so repeated calls in an agent loop can
reuse cached prefix tokens. The volatile tail -- the most recent
tool_result-containing turn, where new tool output lands -- is left
unmarked.
"""
from __future__ import annotations

import copy
from typing import Any

_CACHE_CONTROL_MARKER = {"type": "ephemeral"}


def _get_content(message: Any) -> Any:
    return message.get("content") if isinstance(message, dict) else getattr(message, "content", None)


def _has_tool_result(message: Any) -> bool:
    content = _get_content(message)
    if not isinstance(content, list):
        return False
    for block in content:
        block_type = block.get("type") if isinstance(block, dict) else getattr(block, "type", None)
        if block_type == "tool_result":
            return True
    return False


def place_cache_control(messages: list) -> list:
    """Return a deep-copied `messages` list with a `cache_control` breakpoint
    inserted on the last content block of the stable prefix (system prompt +
    all messages except the most recent tool_result-containing turn). Does
    not mutate the input list."""
    if not messages:
        return messages

    result = copy.deepcopy(messages)

    volatile_index = None
    for idx in range(len(result) - 1, -1, -1):
        if _has_tool_result(result[idx]):
            volatile_index = idx
            break

    if volatile_index is None:
        volatile_index = len(result) - 1

    prefix_end = volatile_index - 1
    if prefix_end < 0:
        return result

    content = _get_content(result[prefix_end])
    if not isinstance(content, list) or not content:
        return result

    last_block = content[-1]
    if isinstance(last_block, dict):
        last_block["cache_control"] = dict(_CACHE_CONTROL_MARKER)
    else:
        last_block.cache_control = dict(_CACHE_CONTROL_MARKER)

    return result


def place_system_cache_control(system: Any) -> Any:
    """Convert a plain-string `system` prompt into a cache_control-marked
    content block list.

    A `cache_control` marker can only attach to a content block, not to a
    bare string -- so a system prompt passed as `system="..."` has nowhere
    to hang the marker and is structurally ineligible for caching, even
    though it's usually the most stable, static part of the request. This
    wraps it into the block form Anthropic's caching requires.

    `None` and inputs already given as a list of blocks are returned
    unchanged (a list is assumed to be pre-structured by the caller)."""
    if system is None or isinstance(system, list):
        return system
    return [{"type": "text", "text": system, "cache_control": dict(_CACHE_CONTROL_MARKER)}]
