"""Tool registry, result caching, and safe tool execution.

Three concerns live here, in the order an agent meets them:

* :class:`ToolRegistry` — what tools exist, what they look like to the
  model, and which Python callable backs each one.
* :class:`ToolCache` — a TTL cache so a live run does not pay for the same
  call twice.
* :class:`SafeToolExecutor` — runs a tool without letting its failure take
  down the run, and refuses to run anything sitting behind an approval gate.
"""

from __future__ import annotations

import copy
import hashlib
import json
import time
from typing import Any, Callable, Iterable, Optional

from .models import ToolResult, ToolSchema

__all__ = [
    "APPROVAL_REQUIRED",
    "DuplicateToolError",
    "SafeToolExecutor",
    "ToolCache",
    "ToolNotFoundError",
    "ToolRegistry",
    "requires_approval",
]


def _canonical_json(params: dict[str, Any]) -> str:
    """Serialize params to JSON with sorted keys, for stable hashing."""
    return json.dumps(params, sort_keys=True, separators=(",", ":"), default=str)


# --------------------------------------------------------------------------
# Registry
# --------------------------------------------------------------------------


class ToolNotFoundError(KeyError):
    """Raised when a tool name is not present in the registry."""


class DuplicateToolError(ValueError):
    """Raised when registering a name the registry already holds.

    Silently overwriting a tool would let two different implementations
    answer to the same name depending on import order, so re-registration
    has to be explicit via ``replace=True``.
    """


class ToolRegistry:
    """Maps tool names to their schema and backing implementation.

    The registry is the single source of truth for what an agent can call:
    it renders the schemas the model sees (:meth:`to_anthropic_tools`) and
    resolves the callables the executor runs (:meth:`get`), so the two can
    never drift apart.
    """

    def __init__(self) -> None:
        """Create an empty registry."""
        self._schemas: dict[str, ToolSchema] = {}
        self._funcs: dict[str, Callable[..., Any]] = {}

    def register(
        self,
        schema: ToolSchema,
        func: Callable[..., Any],
        *,
        replace: bool = False,
    ) -> None:
        """Register a tool's schema and its implementation.

        Args:
            schema: The tool's public contract, as shown to the model.
            func: The callable that implements the tool.
            replace: Allow overwriting an already-registered name.

        Raises:
            DuplicateToolError: If the name is taken and ``replace`` is False.
            TypeError: If ``func`` is not callable.
            ValueError: If ``schema.required`` names a parameter that
                ``schema.params`` does not declare — the model would be told
                to always send a parameter the schema never defines.
        """
        if not callable(func):
            raise TypeError(
                f"Implementation for tool {schema.name!r} is not callable: "
                f"{type(func).__name__}."
            )

        if schema.name in self._schemas and not replace:
            raise DuplicateToolError(
                f"Tool {schema.name!r} is already registered. Pass "
                f"replace=True to overwrite it."
            )

        undeclared = [
            name for name in schema.required if name not in schema.params
        ]
        if undeclared:
            raise ValueError(
                f"Tool {schema.name!r} marks {undeclared} as required but "
                f"does not declare them in params "
                f"{sorted(schema.params)}."
            )

        self._schemas[schema.name] = schema
        self._funcs[schema.name] = func

    def get(self, name: str) -> Callable[..., Any]:
        """Return the callable implementing ``name``.

        Args:
            name: Registered tool name.

        Returns:
            The tool's implementation.

        Raises:
            ToolNotFoundError: If no such tool is registered.
        """
        try:
            return self._funcs[name]
        except KeyError:
            raise ToolNotFoundError(self._not_found_message(name)) from None

    def get_schema(self, name: str) -> ToolSchema:
        """Return the :class:`~agentmeshai.models.ToolSchema` for ``name``.

        Args:
            name: Registered tool name.

        Returns:
            The tool's schema.

        Raises:
            ToolNotFoundError: If no such tool is registered.
        """
        try:
            return self._schemas[name]
        except KeyError:
            raise ToolNotFoundError(self._not_found_message(name)) from None

    def all_schemas(self) -> list[ToolSchema]:
        """Return every registered schema, in registration order."""
        return list(self._schemas.values())

    def names(self) -> list[str]:
        """Return every registered tool name, in registration order."""
        return list(self._schemas)

    def to_anthropic_tools(self) -> list[dict[str, Any]]:
        """Render the registry as the Anthropic API's ``tools`` parameter.

        Each schema becomes the wire shape the Messages API expects — a
        ``name``, a ``description``, and a JSON Schema ``input_schema``
        object whose ``properties`` are the tool's params:

        .. code-block:: python

            {
                "name": "search_web",
                "description": "Search the web for a query.",
                "input_schema": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                },
            }

        Returns:
            A list of tool definitions, safe to pass straight to
            ``client.messages.create(tools=...)``. Each call returns a deep
            copy, so a caller that annotates or trims the rendered tools —
            down to the individual parameter schemas — never corrupts the
            registry's own.
        """
        return [
            {
                "name": schema.name,
                "description": schema.description,
                "input_schema": {
                    "type": "object",
                    "properties": copy.deepcopy(schema.params),
                    "required": list(schema.required),
                },
            }
            for schema in self._schemas.values()
        ]

    def _not_found_message(self, name: str) -> str:
        return (
            f"No tool registered under {name!r}. "
            f"Registered tools: {sorted(self._schemas) or 'none'}."
        )

    def __contains__(self, name: object) -> bool:
        return name in self._schemas

    def __len__(self) -> int:
        return len(self._schemas)

    def __repr__(self) -> str:
        return f"ToolRegistry(tools={sorted(self._schemas)})"


# --------------------------------------------------------------------------
# Caching
# --------------------------------------------------------------------------

# This cache is deliberately NOT the replay log, and the two solve different
# problems: the cache reduces redundant calls WITHIN a single live run (ask
# the same tool the same question twice, pay once), while the replay log
# reproduces a PAST run exactly (every recorded call is served back in the
# order it originally happened). A cache hit is an optimization that may or
# may not occur and is free to expire; a replay hit is a correctness
# guarantee that must not. Never back one with the other.


class ToolCache:
    """A TTL, in-memory cache of tool results keyed by name and arguments.

    Entries are keyed by ``md5(tool_name + canonical json of params)``, so
    argument ordering never causes a spurious miss. Expiry is checked lazily
    on read against a monotonic clock, which cannot be skewed by system
    clock changes.

    Attributes:
        hits: Number of reads served from the cache.
        misses: Number of reads that found nothing live.
    """

    def __init__(
        self,
        *,
        default_ttl_seconds: float = 3600,
        time_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        """Create an empty cache.

        Args:
            default_ttl_seconds: TTL applied by :meth:`set` when none is given.
            time_fn: Monotonic clock, injectable so tests can advance time
                without sleeping.
        """
        self.default_ttl_seconds = default_ttl_seconds
        self._time_fn = time_fn
        self._entries: dict[str, tuple[Any, Optional[float]]] = {}
        self.hits = 0
        self.misses = 0

    @staticmethod
    def make_key(tool_name: str, params: dict[str, Any]) -> str:
        """Return the cache key for a call.

        Args:
            tool_name: Name of the tool being called.
            params: Arguments the tool is being called with.

        Returns:
            An md5 hex digest over the tool name and its canonicalized
            params. A null byte separates the two so that ``("ab", {...})``
            and ``("a", {"b": ...})`` can never collide.
        """
        payload = f"{tool_name}\x00{_canonical_json(params)}"
        return hashlib.md5(
            payload.encode("utf-8"), usedforsecurity=False
        ).hexdigest()

    def get(self, tool_name: str, params: dict[str, Any]) -> Any:
        """Return the cached result for a call, or ``None`` if there is none.

        Args:
            tool_name: Name of the tool being called.
            params: Arguments the tool is being called with.

        Returns:
            The cached value, or ``None`` on a miss or an expired entry.
            A cached value of ``None`` is indistinguishable from a miss —
            use :meth:`has` when that distinction matters.
        """
        key = self.make_key(tool_name, params)
        entry = self._entries.get(key)

        if entry is None:
            self.misses += 1
            return None

        value, expires_at = entry
        if expires_at is not None and self._time_fn() >= expires_at:
            del self._entries[key]
            self.misses += 1
            return None

        self.hits += 1
        return value

    def set(
        self,
        tool_name: str,
        params: dict[str, Any],
        result: Any,
        ttl_seconds: Optional[float] = 3600,
    ) -> None:
        """Cache a tool result.

        Args:
            tool_name: Name of the tool that was called.
            params: Arguments it was called with.
            result: The value to cache.
            ttl_seconds: Seconds the entry stays live. ``None`` caches it
                for the lifetime of the process; a value ``<= 0`` declines
                to cache at all (and drops any existing entry).
        """
        key = self.make_key(tool_name, params)

        if ttl_seconds is not None and ttl_seconds <= 0:
            self._entries.pop(key, None)
            return

        expires_at = (
            None if ttl_seconds is None else self._time_fn() + ttl_seconds
        )
        self._entries[key] = (result, expires_at)

    def has(self, tool_name: str, params: dict[str, Any]) -> bool:
        """Report whether a live (unexpired) entry exists for a call.

        Unlike :meth:`get` this does not move the hit/miss counters, so it
        is safe to probe with.

        Args:
            tool_name: Name of the tool being called.
            params: Arguments the tool is being called with.

        Returns:
            ``True`` if a non-expired entry is cached.
        """
        entry = self._entries.get(self.make_key(tool_name, params))
        if entry is None:
            return False
        _, expires_at = entry
        return expires_at is None or self._time_fn() < expires_at

    def invalidate(self, tool_name: str, params: dict[str, Any]) -> bool:
        """Drop the entry for one call.

        Args:
            tool_name: Name of the tool.
            params: Arguments identifying the entry.

        Returns:
            ``True`` if an entry was removed.
        """
        return self._entries.pop(self.make_key(tool_name, params), None) is not None

    def purge_expired(self) -> int:
        """Drop every expired entry.

        Returns:
            How many entries were removed.
        """
        now = self._time_fn()
        stale = [
            key
            for key, (_, expires_at) in self._entries.items()
            if expires_at is not None and now >= expires_at
        ]
        for key in stale:
            del self._entries[key]
        return len(stale)

    def clear(self) -> None:
        """Drop every entry and reset the hit/miss counters."""
        self._entries.clear()
        self.hits = 0
        self.misses = 0

    def __len__(self) -> int:
        """Number of stored entries, including any not yet purged."""
        return len(self._entries)

    def __repr__(self) -> str:
        return (
            f"ToolCache(entries={len(self._entries)}, hits={self.hits}, "
            f"misses={self.misses})"
        )


# --------------------------------------------------------------------------
# Execution
# --------------------------------------------------------------------------

#: Error prefix marking a result that was gated behind an approval, rather
#: than one that was attempted and failed.
APPROVAL_REQUIRED = "approval_required"


def requires_approval(result: ToolResult) -> bool:
    """Report whether a result was blocked by an approval gate.

    Distinguishes "this never ran, a human must say yes first" from "this
    ran and failed", which are the same ``error`` field but very different
    outcomes for the orchestrator.

    Args:
        result: A result returned by :meth:`SafeToolExecutor.execute`.

    Returns:
        ``True`` if the tool was refused pending approval.
    """
    return result.error is not None and result.error.startswith(APPROVAL_REQUIRED)


class SafeToolExecutor:
    """Runs tools without letting their failures escape.

    Every outcome — success, exception, exhausted retries, or an approval
    gate — comes back as a :class:`~agentmeshai.models.ToolResult`, so a
    misbehaving tool can never take down the run around it. Transient
    failures are retried with exponential backoff.

    Attributes:
        requires_confirmation: Tool names that must not be executed directly.
    """

    def __init__(
        self,
        requires_confirmation: Iterable[str] = (),
        *,
        backoff_base_seconds: float = 0.5,
        sleep_fn: Callable[[float], None] = time.sleep,
        time_fn: Callable[[], float] = time.perf_counter,
    ) -> None:
        """Create an executor.

        Args:
            requires_confirmation: Tool names behind an approval gate.
            backoff_base_seconds: First backoff delay; each further retry
                doubles it.
            sleep_fn: Sleep implementation, injectable so tests need not
                actually wait.
            time_fn: High-resolution clock used to measure latency.
        """
        self.requires_confirmation = set(requires_confirmation)
        self.backoff_base_seconds = backoff_base_seconds
        self._sleep_fn = sleep_fn
        self._time_fn = time_fn

    def execute(
        self,
        func: Callable[..., Any],
        params: dict[str, Any],
        max_retries: int = 2,
        *,
        tool_name: Optional[str] = None,
    ) -> ToolResult:
        """Call a tool, returning its outcome as a result rather than raising.

        The tool is called as ``func(**params)`` and attempted up to
        ``max_retries + 1`` times, sleeping ``backoff_base_seconds * 2**n``
        between attempts. A tool named in :attr:`requires_confirmation` is
        not called at all.

        Args:
            func: The tool implementation to run.
            params: Keyword arguments to call it with.
            max_retries: Retries after the first attempt. ``0`` means a
                single attempt with no retry.
            tool_name: Name recorded on the result and checked against the
                approval gate. Defaults to ``func.__name__``.

        Returns:
            A result whose ``error`` is ``None`` on success. On failure
            ``error`` describes the last exception and names the attempt
            count; when blocked by an approval gate it begins with
            :data:`APPROVAL_REQUIRED` and the tool is never called.
            ``latency_ms`` covers everything the executor spent, retries and
            backoff included.

        Note:
            Only :class:`Exception` is caught. ``KeyboardInterrupt`` and
            ``SystemExit`` propagate, so an operator can always stop a run.
        """
        name = tool_name or getattr(func, "__name__", repr(func))

        if name in self.requires_confirmation:
            return ToolResult(
                tool_name=name,
                result=None,
                error=(
                    f"{APPROVAL_REQUIRED}: tool {name!r} is gated behind an "
                    f"approval and was not executed. Request approval, then "
                    f"run it through an executor that does not gate it."
                ),
                latency_ms=0.0,
            )

        attempts = max(0, max_retries) + 1
        started = self._time_fn()
        last_error: Optional[BaseException] = None

        for attempt in range(attempts):
            try:
                value = func(**params)
            except Exception as exc:  # noqa: BLE001 - surfaced as ToolResult
                last_error = exc
                if attempt < attempts - 1:
                    self._sleep_fn(self.backoff_base_seconds * (2**attempt))
                continue

            return ToolResult(
                tool_name=name,
                result=value,
                error=None,
                latency_ms=self._elapsed_ms(started),
            )

        return ToolResult(
            tool_name=name,
            result=None,
            error=(
                f"{type(last_error).__name__}: {last_error} "
                f"(failed after {attempts} attempt(s))"
            ),
            latency_ms=self._elapsed_ms(started),
        )

    def _elapsed_ms(self, started: float) -> float:
        """Milliseconds elapsed since ``started``."""
        return (self._time_fn() - started) * 1000.0

    def __repr__(self) -> str:
        return (
            f"SafeToolExecutor("
            f"requires_confirmation={sorted(self.requires_confirmation)})"
        )
