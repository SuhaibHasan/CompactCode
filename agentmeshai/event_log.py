"""Append-only event log, deterministic replay, and cost tracking.

This module is the backbone of agentmeshai's two headline guarantees:

* **Deterministic replay.** Every non-deterministic interaction (LLM calls,
  tool calls) is recorded as an :class:`~agentmeshai.models.Event` with a
  monotonic sequence number and persisted to a JSONL file. A
  :class:`ReplayLog` reads that file back and hands recorded responses to an
  agent keyed by ``(event type, input hash)``, so a past run can be
  reproduced exactly without re-issuing a single real call.

* **Hard budget enforcement.** Every ``LLM_CALL`` event that carries token
  counts is priced automatically by a :class:`CostTracker` attached to the
  log, so the running total is always queryable and guardrails can halt a
  run the moment it crosses its ceiling.

The recording convention that makes replay work is deliberately simple: a
recorded event's payload carries the hash of the call's inputs under
``"input_hash"`` and the value that was returned under ``"response"``.
Use :func:`hash_input` to compute the former.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator, NamedTuple, Optional, Union

from .models import Event, EventType

__all__ = [
    "COST_KEY",
    "CostTracker",
    "DEFAULT_PRICING",
    "EventLog",
    "INPUT_HASH_KEY",
    "RESPONSE_KEY",
    "ReplayDivergenceError",
    "ReplayLog",
    "ReplayMismatchError",
    "UnknownModelError",
    "event_from_dict",
    "event_to_dict",
    "hash_input",
]

PathLike = Union[str, "os.PathLike[str]"]

#: Payload key holding the hash of a call's inputs, used as the replay key.
INPUT_HASH_KEY = "input_hash"

#: Payload key holding the value a recorded call returned.
RESPONSE_KEY = "response"

#: Payload key holding the USD cost of a priced ``LLM_CALL`` event.
COST_KEY = "cost_usd"


# --------------------------------------------------------------------------
# Hashing
# --------------------------------------------------------------------------


def hash_input(data: dict[str, Any]) -> str:
    """Return a stable content hash for a call's inputs.

    The mapping is serialized to JSON with sorted keys (recursively) so that
    two logically identical inputs always hash to the same value regardless
    of dict ordering. Values that are not JSON-serializable fall back to
    their ``str()`` form.

    MD5 is used for content addressing only — never for security — so it is
    requested with ``usedforsecurity=False`` to stay usable on hardened
    (e.g. FIPS) builds.

    Args:
        data: The call inputs to hash (e.g. model, prompt, tool arguments).

    Returns:
        The hex digest of the canonical JSON encoding of ``data``.
    """
    canonical = json.dumps(
        data, sort_keys=True, separators=(",", ":"), default=str
    )
    return hashlib.md5(
        canonical.encode("utf-8"), usedforsecurity=False
    ).hexdigest()


# --------------------------------------------------------------------------
# Cost tracking
# --------------------------------------------------------------------------


class UnknownModelError(KeyError):
    """Raised when a model has no pricing entry in a :class:`CostTracker`.

    Pricing an unknown model at zero would silently undermine budget
    enforcement, so an unpriced model is an error rather than a free call.
    Register the model with :meth:`CostTracker.set_pricing` to resolve it.
    """


def _per_token(price_per_million: float) -> float:
    """Convert a price quoted per million tokens into a per-token price."""
    return price_per_million / 1_000_000


#: Per-token USD prices, keyed by model id. Prices are written as their
#: familiar per-million-token quotes divided by 1e6 so they stay readable
#: and are easy to edit as list prices change.
DEFAULT_PRICING: dict[str, dict[str, float]] = {
    # Claude Opus — highest capability tier.
    "claude-opus-5": {
        "input": _per_token(5.00),
        "output": _per_token(25.00),
    },
    "claude-opus-4-8": {
        "input": _per_token(5.00),
        "output": _per_token(25.00),
    },
    # Claude Sonnet — balanced speed and intelligence.
    "claude-sonnet-5": {
        "input": _per_token(3.00),
        "output": _per_token(15.00),
    },
    "claude-sonnet-4-6": {
        "input": _per_token(3.00),
        "output": _per_token(15.00),
    },
    # Claude Haiku — fastest and cheapest.
    "claude-haiku-4-5": {
        "input": _per_token(1.00),
        "output": _per_token(5.00),
    },
    # Non-Anthropic models a ModelRouter (agentmeshai.router) may route to.
    # Approximate public list prices at time of writing, not verified
    # against either provider's current pricing page — update as prices
    # change, same as every entry in this table.
    "gpt-4o": {
        "input": _per_token(2.50),
        "output": _per_token(10.00),
    },
    "gpt-4o-mini": {
        "input": _per_token(0.15),
        "output": _per_token(0.60),
    },
    "deepseek-chat": {
        "input": _per_token(0.27),
        "output": _per_token(1.10),
    },
    "deepseek-reasoner": {
        "input": _per_token(0.55),
        "output": _per_token(2.19),
    },
    "gemini-3.1-pro-preview": {
        "input": _per_token(2.00),
        "output": _per_token(12.00),
    },
    "gemini-3.7-flash": {
        "input": _per_token(0.75),
        "output": _per_token(3.75),
    },
    # Groq-hosted Llama, the router's default "llama-" host now that
    # Meta's own Llama API is retired (see docs/router.md). Groq moved
    # this specific model to enterprise-only pricing in August 2026;
    # this is its last known public per-token rate, kept so cost
    # estimation doesn't simply crash for it — update if/when it's
    # public again, or drop it if it never is.
    "llama-3.3-70b-versatile": {
        "input": _per_token(0.59),
        "output": _per_token(0.79),
    },
    "llama-4-scout-17b-16e-instruct": {
        "input": _per_token(0.11),
        "output": _per_token(0.34),
    },
}


class CostTracker:
    """Prices model calls and accumulates a running USD total.

    Pricing is a plain, editable mapping of model id to per-token input and
    output prices, seeded from :data:`DEFAULT_PRICING`. Model ids are
    resolved by exact match first, then by longest matching prefix, so dated
    snapshot ids (e.g. ``claude-haiku-4-5-20251001``) resolve to their base
    model's pricing without a separate entry.

    Attributes:
        pricing: Mutable per-token pricing table for this tracker.
        total_cost_usd: Running total of all costs added so far.
        call_count: Number of calls priced via :meth:`add_call`.
    """

    def __init__(
        self, pricing: Optional[dict[str, dict[str, float]]] = None
    ) -> None:
        """Initialize the tracker.

        Args:
            pricing: Per-token pricing table to use. Defaults to a copy of
                :data:`DEFAULT_PRICING`; the copy means edits to one
                tracker never leak into another.
        """
        source = DEFAULT_PRICING if pricing is None else pricing
        self.pricing: dict[str, dict[str, float]] = {
            model: dict(prices) for model, prices in source.items()
        }
        self.total_cost_usd: float = 0.0
        self.call_count: int = 0

    def set_pricing(
        self, model: str, input_price: float, output_price: float
    ) -> None:
        """Register or overwrite per-token pricing for a model.

        Args:
            model: Model id to price.
            input_price: USD cost of a single input token.
            output_price: USD cost of a single output token.
        """
        self.pricing[model] = {"input": input_price, "output": output_price}

    def price_for(self, model: str) -> dict[str, float]:
        """Return the per-token prices for ``model``.

        Args:
            model: Model id to look up.

        Returns:
            A mapping with ``"input"`` and ``"output"`` per-token prices.

        Raises:
            UnknownModelError: If no exact or prefix match exists.
        """
        if model in self.pricing:
            return self.pricing[model]

        prefixes = [known for known in self.pricing if model.startswith(known)]
        if prefixes:
            return self.pricing[max(prefixes, key=len)]

        raise UnknownModelError(
            f"No pricing registered for model {model!r}. Known models: "
            f"{sorted(self.pricing)}. Call set_pricing() to add it."
        )

    def estimate(
        self, model: str, input_tokens: int, output_tokens: int
    ) -> float:
        """Return the USD cost of a call without accumulating it.

        Args:
            model: Model the call was issued against.
            input_tokens: Number of input tokens consumed.
            output_tokens: Number of output tokens produced.

        Returns:
            The cost of the call in USD.

        Raises:
            UnknownModelError: If the model has no pricing entry.
        """
        prices = self.price_for(model)
        return (
            input_tokens * prices["input"] + output_tokens * prices["output"]
        )

    def add_call(
        self, model: str, input_tokens: int, output_tokens: int
    ) -> float:
        """Price a call, add it to the running total, and return its cost.

        Args:
            model: Model the call was issued against.
            input_tokens: Number of input tokens consumed.
            output_tokens: Number of output tokens produced.

        Returns:
            The cost of this single call in USD.

        Raises:
            UnknownModelError: If the model has no pricing entry.
        """
        cost = self.estimate(model, input_tokens, output_tokens)
        self.total_cost_usd += cost
        self.call_count += 1
        return cost

    def add_recorded_cost(self, cost_usd: float) -> None:
        """Add an already-computed cost to the running total.

        Used when replaying or reloading a log whose events were priced
        when they were first recorded, so costs are restored rather than
        recomputed (and never double-counted).

        Args:
            cost_usd: The previously recorded cost, in USD.
        """
        self.total_cost_usd += cost_usd
        self.call_count += 1

    def reset(self) -> None:
        """Clear the running total and call count, keeping the pricing table."""
        self.total_cost_usd = 0.0
        self.call_count = 0

    def __repr__(self) -> str:
        return (
            f"CostTracker(total_cost_usd={self.total_cost_usd:.6f}, "
            f"call_count={self.call_count})"
        )


# --------------------------------------------------------------------------
# Serialization
# --------------------------------------------------------------------------


def event_to_dict(event: Event) -> dict[str, Any]:
    """Serialize an :class:`~agentmeshai.models.Event` to a JSON-safe dict.

    Args:
        event: The event to serialize.

    Returns:
        A dict whose values are all JSON-encodable. The enum ``type`` becomes
        its string value and ``timestamp`` becomes an ISO 8601 string, which
        preserves microseconds and timezone so the round trip is exact.
    """
    return {
        "id": event.id,
        "type": event.type.value,
        "timestamp": event.timestamp.isoformat(),
        "agent_name": event.agent_name,
        "payload": event.payload,
        "parent_event_id": event.parent_event_id,
        "run_id": event.run_id,
        "seq": event.seq,
    }


def event_from_dict(data: dict[str, Any]) -> Event:
    """Rebuild an :class:`~agentmeshai.models.Event` from its dict form.

    Args:
        data: A mapping produced by :func:`event_to_dict`.

    Returns:
        An event equal to the one that was serialized.
    """
    return Event(
        type=EventType(data["type"]),
        agent_name=data["agent_name"],
        payload=data["payload"],
        id=data["id"],
        timestamp=datetime.fromisoformat(data["timestamp"]),
        parent_event_id=data.get("parent_event_id"),
        run_id=data.get("run_id"),
        seq=data.get("seq"),
    )


# --------------------------------------------------------------------------
# Event log
# --------------------------------------------------------------------------


class EventLog:
    """An append-only log of events, optionally persisted to JSONL.

    Each appended event is stamped with a monotonic sequence number (and the
    log's ``run_id``, when it has one), priced if it is a billable
    ``LLM_CALL``, held in memory, and — when the log has a ``path`` — flushed
    to disk immediately so the record survives a crash mid-run.

    Attributes:
        path: JSONL file appended to on every write, or ``None`` for an
            in-memory-only log.
        run_id: Run this log belongs to. Stamped onto appended events that
            do not already carry one.
        cost_tracker: Tracker used to price ``LLM_CALL`` events.
    """

    def __init__(
        self,
        path: Optional[PathLike] = None,
        *,
        run_id: Optional[str] = None,
        cost_tracker: Optional[CostTracker] = None,
    ) -> None:
        """Initialize the log.

        Args:
            path: Where to persist events as JSONL. Parent directories are
                created on first write. An existing file is appended to, not
                truncated — use :meth:`to_jsonl` for a clean full snapshot.
            run_id: Run id stamped onto appended events lacking one.
            cost_tracker: Tracker to price ``LLM_CALL`` events with. A fresh
                :class:`CostTracker` is created when omitted.
        """
        self.path: Optional[Path] = Path(path) if path is not None else None
        self.run_id = run_id
        self.cost_tracker = (
            cost_tracker if cost_tracker is not None else CostTracker()
        )
        self._events: list[Event] = []
        self._next_seq: int = 0
        # One orchestrated run shares a single log across agents running in
        # parallel threads, so sequence assignment, the in-memory list, and
        # the file write have to happen as one atomic step.
        self._lock = threading.Lock()

    # -- properties --------------------------------------------------------

    @property
    def events(self) -> list[Event]:
        """All events held by this log, in append order (a shallow copy)."""
        with self._lock:
            return list(self._events)

    @property
    def total_cost_usd(self) -> float:
        """Running USD total across every priced event in this log."""
        return self.cost_tracker.total_cost_usd

    # -- writing -----------------------------------------------------------

    def append(self, event: Event) -> None:
        """Append an event to the log.

        The event is mutated in place: it is assigned the next sequence
        number (unless it already carries one, as when loading a recorded
        log) and the log's ``run_id`` if it has none. ``LLM_CALL`` events
        are priced — an event whose payload already holds a ``cost_usd``
        has that value restored into the running total, otherwise a cost is
        computed from ``model``/``input_tokens``/``output_tokens`` and
        written back into the payload so the persisted record carries it.

        Args:
            event: The event to append.

        Raises:
            UnknownModelError: If a billable ``LLM_CALL`` names a model with
                no pricing entry.
        """
        with self._lock:
            if event.seq is None:
                event.seq = self._next_seq
            self._next_seq = max(self._next_seq, event.seq + 1)

            if event.run_id is None:
                event.run_id = self.run_id

            self._price(event)
            self._events.append(event)

            if self.path is not None:
                self._persist(event)

    def _price(self, event: Event) -> None:
        """Price an ``LLM_CALL`` event and record its cost in the payload."""
        if event.type is not EventType.LLM_CALL:
            return

        payload = event.payload
        if COST_KEY in payload:
            self.cost_tracker.add_recorded_cost(payload[COST_KEY])
            return

        model = payload.get("model")
        if model is None:
            return

        payload[COST_KEY] = self.cost_tracker.add_call(
            model,
            payload.get("input_tokens", 0),
            payload.get("output_tokens", 0),
        )

    def _persist(self, event: Event) -> None:
        """Append a single event to the log's JSONL file and flush it."""
        assert self.path is not None
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event_to_dict(event)) + "\n")

    # -- reading -----------------------------------------------------------

    def get_events(self, run_id: Optional[str] = None) -> list[Event]:
        """Return events in sequence order, optionally scoped to one run.

        Args:
            run_id: Return only events belonging to this run. When ``None``,
                every event in the log is returned.

        Returns:
            The matching events, ordered by their sequence numbers.
        """
        with self._lock:
            events = list(self._events)
        if run_id is not None:
            events = [event for event in events if event.run_id == run_id]
        return sorted(events, key=lambda event: event.seq or 0)

    # -- serialization -----------------------------------------------------

    def to_jsonl(self, path: PathLike) -> None:
        """Write the full log to ``path`` as JSONL, one event per line.

        Unlike the incremental persistence done by :meth:`append`, this
        replaces any existing file, producing a clean snapshot of the run.

        Args:
            path: Destination file. Parent directories are created.
        """
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("w", encoding="utf-8") as handle:
            for event in self.get_events():
                handle.write(json.dumps(event_to_dict(event)) + "\n")

    @classmethod
    def from_jsonl(
        cls,
        path: PathLike,
        *,
        run_id: Optional[str] = None,
        cost_tracker: Optional[CostTracker] = None,
    ) -> "EventLog":
        """Load a log from a JSONL file written by :meth:`to_jsonl`.

        The returned log is not bound to a file, so loading a recording
        never appends to it. Recorded sequence numbers, run ids, and costs
        are preserved rather than recomputed.

        Args:
            path: JSONL file to read.
            run_id: Run id for the new log.
            cost_tracker: Tracker for the new log.

        Returns:
            A log containing every event in the file, in order.
        """
        log = cls(path=None, run_id=run_id, cost_tracker=cost_tracker)
        for event in _read_jsonl(Path(path)):
            log.append(event)
        return log

    # -- dunder ------------------------------------------------------------

    def __len__(self) -> int:
        return len(self._events)

    def __iter__(self) -> Iterator[Event]:
        return iter(self.get_events())

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(events={len(self._events)}, "
            f"total_cost_usd={self.total_cost_usd:.6f})"
        )


def _read_jsonl(path: Path) -> Iterator[Event]:
    """Yield the events recorded in a JSONL file, skipping blank lines."""
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield event_from_dict(json.loads(line))


# --------------------------------------------------------------------------
# Replay
# --------------------------------------------------------------------------


class ReplayMismatchError(Exception):
    """Raised when replay asks for a response that was never recorded.

    This means the replayed run diverged from the recording — it issued a
    call whose inputs differ from anything in the log — so the run can no
    longer be reproduced faithfully and must not silently fall through to a
    real call.
    """


class ReplayDivergenceError(Exception):
    """Raised when replay repeats a recorded call more often than recorded.

    The inputs still match a recorded call, but the code being replayed has
    now made that call more times than the original run did — an extra loop
    iteration, a retry that did not happen before, a changed control flow.
    That is a real behavioral divergence between the recording and the
    current code, and it surfaces here, at the exact step where the two stop
    agreeing, rather than being papered over with a stale response that
    fails confusingly several steps later.

    Attributes:
        run_id: Run the exhausted recording belongs to, if it carried one.
        seq: Sequence number of the last recorded event for this key — the
            point in the recording the replay ran past.
        event_type: Kind of call that diverged.
        input_hash: Hash of the diverging call's inputs.
        recorded_count: How many responses the recording holds for this key.
        requested_count: How many times replay has now asked for this key,
            including the request that raised.
    """

    def __init__(
        self,
        *,
        run_id: Optional[str],
        seq: Optional[int],
        event_type: EventType,
        input_hash: str,
        recorded_count: int,
        requested_count: int,
        source_path: Optional[Path] = None,
    ) -> None:
        self.run_id = run_id
        self.seq = seq
        self.event_type = event_type
        self.input_hash = input_hash
        self.recorded_count = recorded_count
        self.requested_count = requested_count
        self.source_path = source_path

        location = f"run {run_id!r}" if run_id is not None else "the recording"
        super().__init__(
            f"Replay diverged from {location} at recorded event seq={seq}: "
            f"{event_type.value} with input hash {input_hash!r} was recorded "
            f"{recorded_count} time(s) but replay has now requested it "
            f"{requested_count} time(s). The code being replayed makes this "
            f"call more often than the recorded run did."
            + (f" Recording: {source_path}." if source_path is not None else "")
        )


class _RecordedCall(NamedTuple):
    """One recorded response, with where in the recording it came from."""

    response: Any
    seq: Optional[int]
    run_id: Optional[str]


class ReplayLog(EventLog):
    """An event log loaded from a recording, used to short-circuit real calls.

    During replay an agent hashes the inputs it is about to send and asks
    the replay log for the recorded response instead of issuing the call.
    Because a run may legitimately repeat an identical call, responses for a
    given key are handed back in recorded order.

    Asking for a key more times than it was recorded means the current code
    no longer matches the recorded run, so by default that raises
    :class:`ReplayDivergenceError` at the exact diverging step. Passing
    ``on_exhaustion="repeat_last"`` restores the older, forgiving behavior of
    repeating the final recorded response — available, but never the silent
    default. Call :meth:`reset_cursors` to replay from the top.

    Attributes:
        source_path: The JSONL recording this log was loaded from.
        on_exhaustion: What to do when a key's recorded responses run out —
            ``"raise"`` (default) or ``"repeat_last"``.
    """

    #: Accepted values for the ``on_exhaustion`` policy.
    ON_EXHAUSTION_POLICIES = ("raise", "repeat_last")

    def __init__(
        self,
        source_path: PathLike,
        *,
        path: Optional[PathLike] = None,
        run_id: Optional[str] = None,
        cost_tracker: Optional[CostTracker] = None,
        on_exhaustion: str = "raise",
    ) -> None:
        """Load a recording and build its replay index.

        Args:
            source_path: JSONL recording to replay.
            path: Optional file to persist newly appended events to. Left
                as ``None`` so replay never writes back over a recording.
            run_id: Run id for this log.
            cost_tracker: Tracker for this log.
            on_exhaustion: Behavior when a key's recorded responses are
                exhausted. ``"raise"`` (default) reports the divergence;
                ``"repeat_last"`` returns the final recorded response.

        Raises:
            ValueError: If ``on_exhaustion`` is not a recognized policy.
        """
        if on_exhaustion not in self.ON_EXHAUSTION_POLICIES:
            raise ValueError(
                f"on_exhaustion must be one of "
                f"{list(self.ON_EXHAUSTION_POLICIES)}, got {on_exhaustion!r}."
            )

        super().__init__(path=None, run_id=run_id, cost_tracker=cost_tracker)
        self.source_path = Path(source_path)
        self.on_exhaustion = on_exhaustion
        self._index: dict[tuple[EventType, str], list[_RecordedCall]] = {}
        self._cursors: dict[tuple[EventType, str], int] = {}

        for event in _read_jsonl(self.source_path):
            super().append(event)
        self._build_index()

        # Only start persisting once the recording is fully loaded, so
        # replaying into a new file never echoes the recording back out.
        self.path = Path(path) if path is not None else None

    @classmethod
    def from_jsonl(  # type: ignore[override]
        cls,
        path: PathLike,
        *,
        run_id: Optional[str] = None,
        cost_tracker: Optional[CostTracker] = None,
        on_exhaustion: str = "raise",
    ) -> "ReplayLog":
        """Load a replay log from a JSONL recording.

        Args:
            path: JSONL recording to replay.
            run_id: Run id for this log.
            cost_tracker: Tracker for this log.
            on_exhaustion: Exhaustion policy, see :meth:`__init__`.

        Returns:
            A :class:`ReplayLog` over the recording.
        """
        return cls(
            path,
            run_id=run_id,
            cost_tracker=cost_tracker,
            on_exhaustion=on_exhaustion,
        )

    def _build_index(self) -> None:
        """Group recorded responses by ``(event type, input hash)``."""
        self._index.clear()
        self._cursors.clear()
        for event in self.get_events():
            input_hash = event.payload.get(INPUT_HASH_KEY)
            if input_hash is None:
                continue
            key = (event.type, input_hash)
            self._index.setdefault(key, []).append(
                _RecordedCall(
                    response=_response_of(event.payload),
                    seq=event.seq,
                    run_id=event.run_id,
                )
            )

    @staticmethod
    def _coerce(event_type: Union[EventType, str]) -> EventType:
        """Accept either an :class:`EventType` or its string value."""
        return (
            event_type
            if isinstance(event_type, EventType)
            else EventType(event_type)
        )

    def has_recorded_response(
        self, event_type: Union[EventType, str], input_hash: str
    ) -> bool:
        """Report whether a response was recorded for this key.

        Args:
            event_type: The kind of call being replayed.
            input_hash: Hash of the call's inputs, from :func:`hash_input`.

        Returns:
            ``True`` if a recorded response exists for the key.
        """
        return (self._coerce(event_type), input_hash) in self._index

    def get_recorded_response(
        self, event_type: Union[EventType, str], input_hash: str
    ) -> Any:
        """Return the recorded response for a call, short-circuiting it.

        Args:
            event_type: The kind of call being replayed (e.g.
                ``EventType.LLM_CALL``), as an enum member or its value.
            input_hash: Hash of the call's inputs, from :func:`hash_input`.

        Returns:
            The value recorded under ``"response"`` for the matching event,
            or the whole payload when the event carried no ``"response"``
            key. Repeated identical calls are served in recorded order.

        Raises:
            ReplayMismatchError: If nothing was recorded for this key — the
                replay issued a call the recorded run never made.
            ReplayDivergenceError: If this key's recorded responses are
                exhausted — the replay makes this call more often than the
                recorded run did. Suppressed by ``on_exhaustion``.
        """
        resolved = self._coerce(event_type)
        key = (resolved, input_hash)

        responses = self._index.get(key)
        if responses is None:
            recorded = sorted(
                recorded_hash
                for recorded_type, recorded_hash in self._index
                if recorded_type is resolved
            )
            raise ReplayMismatchError(
                f"Replay diverged from the recording: no {resolved.value} "
                f"response recorded for input hash {input_hash!r} in "
                f"{self.source_path}. Recorded {resolved.value} hashes: "
                f"{recorded or 'none'}."
            )

        cursor = self._cursors.get(key, 0)
        # Count this request either way, so requested_count stays accurate
        # across repeated requests under both exhaustion policies.
        self._cursors[key] = cursor + 1

        if cursor < len(responses):
            return responses[cursor].response

        # Exhausted: the replayed code makes this call more often than the
        # recorded run did.
        if self.on_exhaustion == "repeat_last":
            return responses[-1].response

        last = responses[-1]
        raise ReplayDivergenceError(
            run_id=last.run_id,
            seq=last.seq,
            event_type=resolved,
            input_hash=input_hash,
            recorded_count=len(responses),
            requested_count=cursor + 1,
            source_path=self.source_path,
        )

    def reset_cursors(self) -> None:
        """Rewind every replay cursor so the recording can be replayed again."""
        self._cursors.clear()


def _response_of(payload: dict[str, Any]) -> Any:
    """Extract the recorded response from an event payload."""
    if RESPONSE_KEY in payload:
        return payload[RESPONSE_KEY]
    return dict(payload)
