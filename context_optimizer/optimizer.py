"""Top-level orchestration: inspect `messages`, compress oversized
tool_result blocks, place prompt-cache breakpoints, log telemetry, and
return kwargs ready for anthropic.Anthropic().messages.create(**result)."""
from __future__ import annotations

import copy
from typing import Any, Optional

from context_optimizer.cache_control import place_cache_control, place_system_cache_control
from context_optimizer.classifier import classify_and_measure, count_tokens
from context_optimizer.compressors.fallback_llm_compressor import compress_via_llm
from context_optimizer.compressors.pytest_compressor import compress_pytest_output
from context_optimizer.compressors.stacktrace_compressor import compress_stacktrace
from context_optimizer.parser import extract_tool_result_blocks
from context_optimizer.telemetry import log_compression

_COMPRESSORS = {
    "pytest": compress_pytest_output,
    "stacktrace": compress_stacktrace,
}

# In a real agent loop, prepare() is called fresh on the FULL, growing
# message history every turn -- by design (see agent_loop's docstring: the
# caller keeps history uncompressed and lets prepare() re-derive
# compression each call). Without memoization that means every historical
# tool_result gets recompressed from scratch on every single turn. For the
# deterministic rule-based compressors that's merely wasteful; for the LLM
# fallback path it's actively harmful: each recompression is a fresh,
# non-deterministic model call, so the exact same block renders as
# different text turn to turn. Since Anthropic's prompt caching is a strict
# byte-for-byte prefix match, that non-determinism sitting mid-history
# breaks the cache on every turn it's part of -- observed in practice as
# cache_read_input_tokens flatlining while cache_creation_input_tokens (the
# more expensive one) keeps climbing every turn. Keying the cache on
# (log_type, raw_text) makes recompression a pure cache hit whenever the
# same block reappears, which fixes both the wasted Haiku calls and the
# cache-busting non-determinism.
_COMPRESSION_CACHE: dict[tuple[str, str], str] = {}


def clear_compression_cache() -> None:
    """Clear the process-wide memoized-compression cache. The cache is
    unbounded for the lifetime of the process; call this in a long-running
    server between unrelated conversations, or in tests, if memory growth
    or cross-run isolation matters."""
    _COMPRESSION_CACHE.clear()


def _set_block_text(message: Any, block_index: int, new_text: str) -> None:
    content = message["content"] if isinstance(message, dict) else message.content
    block = content[block_index]
    is_list_content = isinstance(
        block.get("content") if isinstance(block, dict) else getattr(block, "content", None),
        list,
    )
    new_content = [{"type": "text", "text": new_text}] if is_list_content else new_text
    if isinstance(block, dict):
        block["content"] = new_content
    else:
        block.content = new_content


def prepare(
    messages: list,
    tools: Optional[list] = None,
    system: Optional[str] = None,
    client: Any = None,
    telemetry_db_path: Optional[str] = None,
) -> dict:
    """Compress oversized tool_result blocks in `messages`, place prompt-cache
    breakpoints on the stable message prefix and on `system` (converting a
    plain-string system prompt into a cache_control-marked block list), log
    telemetry, and return kwargs for anthropic.Anthropic().messages.create(
    **result). Does not mutate inputs."""
    refs = extract_tool_result_blocks(messages)
    new_messages = copy.deepcopy(messages)

    for ref in refs:
        classification = classify_and_measure(ref.text)
        if not classification.needs_compression:
            continue

        cache_key = (classification.log_type, ref.text)
        compressed_text = _COMPRESSION_CACHE.get(cache_key)
        if compressed_text is None:
            compressor = _COMPRESSORS.get(classification.log_type)
            if compressor is not None:
                compressed_text = compressor(ref.text)
            elif client is not None:
                compressed_text = compress_via_llm(ref.text, client)
            else:
                # "unknown" block with no LLM client configured -- leave it
                # untouched rather than dropping information silently.
                continue
            _COMPRESSION_CACHE[cache_key] = compressed_text

        _set_block_text(new_messages[ref.message_index], ref.block_index, compressed_text)

        log_compression(
            block_type=classification.log_type,
            tokens_before=classification.token_count,
            tokens_after=count_tokens(compressed_text),
            db_path=telemetry_db_path,
        )

    new_messages = place_cache_control(new_messages)
    system = place_system_cache_control(system)

    return {"messages": new_messages, "tools": tools, "system": system}
