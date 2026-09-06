"""Walks Anthropic `messages` lists and extracts references to tool_result
content blocks, without mutating the input."""
from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel


class BlockRef(BaseModel):
    message_index: int
    block_index: int
    tool_use_id: Optional[str]
    text: str


def _block_text(block: Any) -> Optional[str]:
    """Extract text from a tool_result block's `content`, which may be a
    plain string or a list of content blocks (e.g. [{"type": "text", ...}])."""
    if isinstance(block, dict):
        content = block.get("content")
    else:
        content = getattr(block, "content", None)

    if content is None:
        return None
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict):
                if item.get("type") == "text":
                    parts.append(item.get("text", ""))
            elif getattr(item, "type", None) == "text":
                parts.append(getattr(item, "text", ""))
        return "\n".join(parts)
    return None


def extract_tool_result_blocks(messages: list) -> list[BlockRef]:
    """Return a BlockRef for every `tool_result` content block found in
    `messages`. Handles both plain dicts and Anthropic SDK typed
    message/content objects. Does not mutate `messages`."""
    refs: list[BlockRef] = []

    for msg_idx, message in enumerate(messages):
        content = message.get("content") if isinstance(message, dict) else getattr(message, "content", None)
        if not isinstance(content, list):
            continue

        for block_idx, block in enumerate(content):
            if isinstance(block, dict):
                block_type = block.get("type")
                tool_use_id = block.get("tool_use_id")
            else:
                block_type = getattr(block, "type", None)
                tool_use_id = getattr(block, "tool_use_id", None)

            if block_type != "tool_result":
                continue

            text = _block_text(block)
            if text is None:
                continue

            refs.append(
                BlockRef(
                    message_index=msg_idx,
                    block_index=block_idx,
                    tool_use_id=tool_use_id,
                    text=text,
                )
            )

    return refs
