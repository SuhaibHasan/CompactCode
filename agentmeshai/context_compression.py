"""Wires the CompactAI context optimizer into the agent loop.

:class:`ContextOptimizer` compresses an oversized tool-result string before
it is appended to the conversation sent to the model, and records one
metrics line per tool call to a run-level JSONL file. Passing an instance
to :class:`~agentmeshai.agent.Agent` (or :class:`~agentmeshai.orchestrator.Orchestrator`)
turns compression on for that run; omitting it (the default, ``None``)
leaves every tool result untouched — on/off is a per-run constructor
argument, never a hardcoded behavior.

Why this doesn't just call ``context_optimizer.optimizer.prepare()``
----------------------------------------------------------------------
CompactAI's own documented usage calls ``prepare()`` fresh on the *entire*
growing ``messages`` list every turn, memoizing compressed output in a
process-local, in-memory cache keyed by ``(log_type, raw_text)`` so a
historical block is not literally recompressed every turn (see CompactAI's
README, "How the number moved"). That memoization fixes redundant work and
turn-to-turn non-determinism *within one live process* — but it does not
survive a process restart, and this framework's replay has a harder
requirement than that: **zero live calls of any kind** while replaying a
recorded run (confirmed for model and tool calls in ``AUDIT.md``). The
compressed-text fallback path (:func:`compress_via_llm`) is a real,
uninstrumented call to a small model — if replay recomputed it fresh, a
replayed run could get different compressed text than the original run
saw, silently diverging the conversation replay is supposed to reproduce
exactly.

So instead, each tool result is compressed exactly once, at the moment it
is created (in :meth:`~agentmeshai.agent.Agent._handle_tool_use`), and the
compression itself is recorded as a first-class, replayable
``CONTEXT_COMPRESSION`` event — the same oracle mechanism
:class:`~agentmeshai.event_log.ReplayLog` already uses for ``LLM_CALL`` and
``TOOL_RESULT``. A live run computes and records the compressed text; a
replayed run serves it back from the recording instead of recompressing,
so the "zero live calls during replay" invariant holds for the optimizer
exactly as it does for everything else. Rule-based compression
(deterministic, no calls) and the LLM fallback (non-deterministic, a real
call) are both covered by the same mechanism — one is simply cheaper to
record.

One consequence worth knowing: a run recorded with the optimizer off has
no ``CONTEXT_COMPRESSION`` events, so replaying it with the optimizer
turned on raises :class:`~agentmeshai.event_log.ReplayMismatchError` — by
design, consistent with this framework's existing "a diverged replay
fails loudly" philosophy, not a bug to work around. Replay a recording
with the same optimizer on/off setting it was made with.

Prompt-cache placement (:func:`place_cache_control` /
:func:`place_system_cache_control`) is reused as-is from CompactAI: both
are pure, deterministic functions of the current message list, so unlike
compression they are simply re-run on every call rather than recorded —
given the same messages, they produce the same output whether live or
replayed.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Union

from context_optimizer.classifier import classify_and_measure, count_tokens
from context_optimizer.compressors.fallback_llm_compressor import compress_via_llm
from context_optimizer.compressors.pytest_compressor import compress_pytest_output
from context_optimizer.compressors.stacktrace_compressor import compress_stacktrace

from .event_log import EventLog, ReplayLog, hash_input
from .models import Event, EventType

__all__ = ["ContextOptimizer"]

_COMPRESSORS = {
    "pytest": compress_pytest_output,
    "stacktrace": compress_stacktrace,
}


@dataclass
class ContextOptimizer:
    """Compresses oversized tool-result text and logs before/after metrics.

    Attributes:
        metrics_path: JSONL file to append one line to per ``compress()``
            call. ``None`` disables metrics logging (compression still
            happens).
        client: An Anthropic client used only for the LLM-fallback path,
            for tool-result text that classifies as neither ``pytest`` nor
            ``stacktrace``. Omit to leave unclassified oversized blocks
            uncompressed rather than guessing at a compression strategy
            for them.
    """

    metrics_path: Optional[Union[str, Path]] = None
    client: Any = None

    def compress(
        self,
        *,
        tool_name: str,
        text: str,
        log: EventLog,
        replay: Optional[ReplayLog],
        run_id: str,
    ) -> str:
        """Compress ``text`` if it's oversized, logging one metrics line.

        Args:
            tool_name: Name of the tool that produced ``text`` — carried
                through to the metrics line so per-tool token usage can be
                broken down later.
            text: The tool result's content, exactly as it would otherwise
                be sent to the model.
            log: This run's event log. A live compression is recorded here
                as a ``CONTEXT_COMPRESSION`` event so a later replay can
                serve it back rather than recomputing it.
            replay: The run's :class:`ReplayLog`, or ``None`` for a live
                run. When set, the compressed text is served from the
                recording instead of being recomputed.
            run_id: Stamped onto the recorded event, matching the
                convention every other event in this run follows.

        Returns:
            The compressed text, or ``text`` unchanged if it doesn't cross
            the compression threshold, or if it needs the LLM fallback and
            no ``client`` was configured.

        Raises:
            ReplayMismatchError: If replaying and this exact text was
                never compressed (or compressed under a different
                classification) in the recording — most commonly, this
                recording was made with the optimizer off.
            ReplayDivergenceError: If replaying and this exact text has
                already been served every response the recording holds
                for it.
        """
        classification = classify_and_measure(text)

        if not classification.needs_compression:
            self._write_metrics(
                run_id,
                tool_name,
                classification.log_type,
                classification.token_count,
                classification.token_count,
                compressed=False,
            )
            return text

        input_hash = hash_input(
            {"log_type": classification.log_type, "text": text}
        )

        if replay is not None:
            compressed = replay.get_recorded_response(
                EventType.CONTEXT_COMPRESSION, input_hash
            )
        else:
            compressed = self._compress_live(classification.log_type, text)
            if compressed is None:
                # An "unknown" block with no LLM client configured: leave
                # it untouched rather than guessing, and nothing to record
                # since no compression happened.
                self._write_metrics(
                    run_id,
                    tool_name,
                    classification.log_type,
                    classification.token_count,
                    classification.token_count,
                    compressed=False,
                )
                return text

            log.append(
                Event(
                    type=EventType.CONTEXT_COMPRESSION,
                    agent_name=tool_name,
                    payload={
                        "tool_name": tool_name,
                        "log_type": classification.log_type,
                        "input_hash": input_hash,
                        "response": compressed,
                    },
                    run_id=run_id,
                )
            )

        tokens_after = count_tokens(compressed)
        self._write_metrics(
            run_id,
            tool_name,
            classification.log_type,
            classification.token_count,
            tokens_after,
            compressed=True,
        )
        return compressed

    def _compress_live(self, log_type: str, text: str) -> Optional[str]:
        """Compress ``text`` for real: rule-based first, then the LLM fallback.

        Returns:
            The compressed text, or ``None`` if ``log_type`` is
            ``"unknown"`` and no ``client`` is configured to fall back to.
        """
        compressor = _COMPRESSORS.get(log_type)
        if compressor is not None:
            return compressor(text)
        if self.client is not None:
            return compress_via_llm(text, self.client)
        return None

    def _write_metrics(
        self,
        run_id: str,
        tool_name: str,
        log_type: str,
        tokens_before: int,
        tokens_after: int,
        *,
        compressed: bool,
    ) -> None:
        """Append one JSON line describing this call to :attr:`metrics_path`."""
        if self.metrics_path is None:
            return
        record = {
            "kind": "tool_compression",
            "timestamp": time.time(),
            "run_id": run_id,
            "tool_name": tool_name,
            "log_type": log_type,
            "tokens_before": tokens_before,
            "tokens_after": tokens_after,
            "compressed": compressed,
        }
        path = Path(self.metrics_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
