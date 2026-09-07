"""Budget, permission, and approval enforcement.

These guards are the "hard" half of agentmeshai's pitch: a run stops when it
reaches a ceiling instead of degrading into a runaway bill, and a gated tool
does not execute until a human says so.

Every guard failure raises a :class:`GuardrailError` carrying structured
detail — which limit, which tool, the values at the moment of the breach —
rather than only a message, because these breaches are recorded as
:class:`~agentmeshai.models.Event` payloads and later inspected
programmatically. Use :meth:`GuardrailError.to_payload` to get that dict.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from .event_log import EventLog, PathLike
from .models import Event, EventType, ToolResult

# Single source of truth for "does this outcome mean a human must approve
# something": registry.requires_approval. ApprovalRequiredError carries the
# ToolResult that predicate accepted rather than re-deriving the condition,
# so the two modules can never disagree about what an approval looks like.
from .registry import requires_approval

__all__ = [
    "ApprovalManager",
    "ApprovalRequiredError",
    "BudgetExceededError",
    "BudgetGuard",
    "GuardrailError",
    "PendingApproval",
    "PermissionDeniedError",
    "PermissionGuard",
    "raise_if_approval_required",
]


class GuardrailError(Exception):
    """Base class for every guardrail breach.

    Attributes:
        event_type: The kind of event this breach is recorded as.
    """

    event_type: EventType = EventType.AGENT_ERROR

    def to_payload(self) -> dict[str, Any]:
        """Return the breach as a JSON-safe event payload.

        Returns:
            A dict suitable as an :class:`~agentmeshai.models.Event`
            payload. Subclasses add their own structured fields.
        """
        return {"error": str(self)}


# --------------------------------------------------------------------------
# Budget
# --------------------------------------------------------------------------


class BudgetExceededError(GuardrailError):
    """Raised when a run reaches one of its hard ceilings.

    Attributes:
        limit: Which ceiling was reached — ``"cost_usd"``, ``"steps"``, or
            ``"wall_clock_seconds"``.
        limit_value: The configured ceiling.
        current_value: The value that reached it.
        current_cost_usd: Total spend at the moment of the breach.
        current_steps: Step count at the moment of the breach.
        elapsed_seconds: Wall-clock elapsed at the moment of the breach.
    """

    event_type = EventType.BUDGET_EXCEEDED

    def __init__(
        self,
        limit: str,
        limit_value: float,
        current_value: float,
        *,
        current_cost_usd: float,
        current_steps: int,
        elapsed_seconds: float,
    ) -> None:
        self.limit = limit
        self.limit_value = limit_value
        self.current_value = current_value
        self.current_cost_usd = current_cost_usd
        self.current_steps = current_steps
        self.elapsed_seconds = elapsed_seconds

        super().__init__(
            f"Budget exceeded: {limit} reached {current_value} of a "
            f"{limit_value} limit. Run state at the breach — "
            f"cost=${current_cost_usd:.6f}, steps={current_steps}, "
            f"elapsed={elapsed_seconds:.3f}s."
        )

    def to_payload(self) -> dict[str, Any]:
        """Return the breach as a JSON-safe event payload."""
        return {
            "error": str(self),
            "limit": self.limit,
            "limit_value": self.limit_value,
            "current_value": self.current_value,
            "current_cost_usd": self.current_cost_usd,
            "current_steps": self.current_steps,
            "elapsed_seconds": self.elapsed_seconds,
        }


class BudgetGuard:
    """Enforces hard ceilings on spend, steps, and wall-clock time.

    Each ceiling is independent and any may be ``None``, meaning unlimited.
    A guard with every ceiling ``None`` permits everything.

    Attributes:
        max_cost_usd: USD ceiling, or ``None`` for unlimited.
        max_steps: Step-count ceiling, or ``None`` for unlimited.
        max_wall_clock_seconds: Time ceiling, or ``None`` for unlimited.
    """

    #: Ceilings are tested in this order, so a run that breaches several at
    #: once always reports the same one.
    CHECK_ORDER = ("cost_usd", "steps", "wall_clock_seconds")

    def __init__(
        self,
        max_cost_usd: Optional[float] = None,
        max_steps: Optional[int] = None,
        max_wall_clock_seconds: Optional[float] = None,
    ) -> None:
        """Create a budget guard.

        Args:
            max_cost_usd: Maximum USD spend, or ``None`` for unlimited.
            max_steps: Maximum steps, or ``None`` for unlimited.
            max_wall_clock_seconds: Maximum elapsed seconds, or ``None``
                for unlimited.
        """
        self.max_cost_usd = max_cost_usd
        self.max_steps = max_steps
        self.max_wall_clock_seconds = max_wall_clock_seconds

    def check(
        self,
        current_cost: float = 0.0,
        current_steps: int = 0,
        elapsed_seconds: float = 0.0,
    ) -> None:
        """Raise if the run has reached any ceiling.

        This is a *pre-flight* gate: it is called before doing more work and
        raises once a limit has been **reached**, not only once it has been
        passed. A run configured for 10 steps that has already taken 10 is
        done, so ``check(current_steps=10)`` raises rather than allowing an
        eleventh.

        Args:
            current_cost: Total USD spent by the run so far.
            current_steps: Steps the run has taken so far.
            elapsed_seconds: Wall-clock seconds since the run started.

        Raises:
            BudgetExceededError: If any configured ceiling has been reached.
                When several have, the first in :attr:`CHECK_ORDER` is
                reported.
        """
        state = {
            "current_cost_usd": current_cost,
            "current_steps": current_steps,
            "elapsed_seconds": elapsed_seconds,
        }
        ceilings: dict[str, tuple[Optional[float], float]] = {
            "cost_usd": (self.max_cost_usd, current_cost),
            "steps": (self.max_steps, current_steps),
            "wall_clock_seconds": (
                self.max_wall_clock_seconds,
                elapsed_seconds,
            ),
        }

        for limit in self.CHECK_ORDER:
            limit_value, current_value = ceilings[limit]
            if limit_value is not None and current_value >= limit_value:
                raise BudgetExceededError(
                    limit, limit_value, current_value, **state
                )

    def __repr__(self) -> str:
        return (
            f"BudgetGuard(max_cost_usd={self.max_cost_usd}, "
            f"max_steps={self.max_steps}, "
            f"max_wall_clock_seconds={self.max_wall_clock_seconds})"
        )


# --------------------------------------------------------------------------
# Permissions
# --------------------------------------------------------------------------


class PermissionDeniedError(GuardrailError):
    """Raised when an agent tries to call a tool it is not allowed to use.

    Attributes:
        tool_name: The tool that was refused.
        allowed_tools: The allowlist in force, or ``None`` if unrestricted.
    """

    event_type = EventType.PERMISSION_DENIED

    def __init__(
        self, tool_name: str, allowed_tools: Optional[list[str]]
    ) -> None:
        self.tool_name = tool_name
        self.allowed_tools = allowed_tools

        permitted = sorted(allowed_tools) if allowed_tools else []
        super().__init__(
            f"Permission denied: tool {tool_name!r} is not in this agent's "
            f"allowlist. Permitted tools: {permitted or 'none'}."
        )

    def to_payload(self) -> dict[str, Any]:
        """Return the breach as a JSON-safe event payload."""
        return {
            "error": str(self),
            "tool_name": self.tool_name,
            "allowed_tools": (
                None if self.allowed_tools is None else list(self.allowed_tools)
            ),
        }


class PermissionGuard:
    """Restricts an agent to an allowlist of tools.

    Attributes:
        allowed_tools: Permitted tool names, or ``None`` to allow all.
    """

    def __init__(self, allowed_tools: Optional[list[str]] = None) -> None:
        """Create a permission guard.

        Args:
            allowed_tools: Tool names this agent may call. ``None`` allows
                every tool. An **empty list allows none** — "no tools" and
                "no restriction" are deliberately different states, so an
                allowlist that was built up dynamically and came out empty
                fails closed rather than silently permitting everything.
        """
        self.allowed_tools = allowed_tools

    def check(self, tool_name: str) -> None:
        """Raise if the agent may not call ``tool_name``.

        Args:
            tool_name: The tool about to be called.

        Raises:
            PermissionDeniedError: If an allowlist is in force and does not
                contain ``tool_name``.
        """
        if self.allowed_tools is None:
            return
        if tool_name not in self.allowed_tools:
            raise PermissionDeniedError(tool_name, self.allowed_tools)

    def __repr__(self) -> str:
        return f"PermissionGuard(allowed_tools={self.allowed_tools})"


# --------------------------------------------------------------------------
# Approval
# --------------------------------------------------------------------------


class ApprovalRequiredError(GuardrailError):
    """Raised when a tool call needs human sign-off before it can run.

    This is the exception form of the approval outcome that
    :class:`~agentmeshai.registry.SafeToolExecutor` returns as a
    :class:`~agentmeshai.models.ToolResult`. The two are the same signal in
    two shapes — the executor never raises, so an orchestrator that would
    rather handle approvals as control flow converts the result here via
    :meth:`from_result` or :func:`raise_if_approval_required`. Whether an
    outcome means "a human must approve" is decided in exactly one place,
    :func:`~agentmeshai.registry.requires_approval`.

    Attributes:
        tool_name: The tool awaiting approval.
        params: The arguments it would be called with, when known.
        result: The gated :class:`~agentmeshai.models.ToolResult`, when the
            error was built from one.
    """

    event_type = EventType.APPROVAL_REQUESTED

    def __init__(
        self,
        tool_name: str,
        *,
        params: Optional[dict[str, Any]] = None,
        result: Optional[ToolResult] = None,
    ) -> None:
        self.tool_name = tool_name
        self.params = params
        self.result = result

        super().__init__(
            f"Approval required: tool {tool_name!r} is gated and was not "
            f"executed. A human must approve this call before it can run."
        )

    @classmethod
    def from_result(
        cls,
        result: ToolResult,
        params: Optional[dict[str, Any]] = None,
    ) -> "ApprovalRequiredError":
        """Build an error from a gated executor result.

        Args:
            result: A result from
                :meth:`~agentmeshai.registry.SafeToolExecutor.execute`.
            params: The arguments the gated call would have used.
                ``ToolResult`` does not carry them, so pass them through to
                make the approval request actionable.

        Returns:
            An error carrying the result, its tool name, and the params.

        Raises:
            ValueError: If ``result`` is not an approval outcome. Building
                one from an ordinary failure would put a second, disagreeing
                definition of "needs approval" into the codebase.
        """
        if not requires_approval(result):
            raise ValueError(
                f"ToolResult for {result.tool_name!r} is not an approval "
                f"outcome (error={result.error!r}); only results accepted by "
                f"registry.requires_approval() can become an "
                f"ApprovalRequiredError."
            )
        return cls(result.tool_name, params=params, result=result)

    def to_payload(self) -> dict[str, Any]:
        """Return the pending approval as a JSON-safe event payload."""
        payload: dict[str, Any] = {
            "error": str(self),
            "tool_name": self.tool_name,
            "params": self.params,
        }
        if self.result is not None:
            payload["result_error"] = self.result.error
            payload["latency_ms"] = self.result.latency_ms
        return payload


def raise_if_approval_required(
    result: ToolResult, params: Optional[dict[str, Any]] = None
) -> ToolResult:
    """Convert a gated executor result into an exception, if it is one.

    Lets a caller that prefers exceptions to sentinel results opt in at the
    call site, without either module re-deciding what an approval means.

    Args:
        result: A result from
            :meth:`~agentmeshai.registry.SafeToolExecutor.execute`.
        params: The arguments the gated call would have used.

    Returns:
        ``result`` unchanged when it is not an approval outcome, so this can
        be used inline.

    Raises:
        ApprovalRequiredError: If the result was gated behind an approval.
    """
    if requires_approval(result):
        raise ApprovalRequiredError.from_result(result, params)
    return result


@dataclass
class PendingApproval:
    """One tool call waiting on a human decision.

    Attributes:
        run_id: Run that paused.
        event_id: Id of the ``APPROVAL_REQUESTED`` event that paused it —
            the handle used to resolve this specific request.
        tool_name: Tool awaiting approval.
        params: Arguments it would be called with.
        agent_name: Agent that requested it.
        requested_at: When the pause happened.
        approved: The decision, or ``None`` while still pending.
        resolver_note: Free-text reason recorded with the decision.
        resolved_at: When the decision was made, if it has been.
    """

    run_id: str
    event_id: str
    tool_name: str
    params: dict[str, Any]
    agent_name: str = ""
    requested_at: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
    approved: Optional[bool] = None
    resolver_note: str = ""
    resolved_at: Optional[datetime] = None

    @property
    def is_pending(self) -> bool:
        """Whether this request is still awaiting a decision."""
        return self.approved is None

    def to_payload(self) -> dict[str, Any]:
        """Return the decision as a JSON-safe event payload."""
        return {
            "run_id": self.run_id,
            "approval_event_id": self.event_id,
            "tool_name": self.tool_name,
            "params": self.params,
            "approved": self.approved,
            "resolver_note": self.resolver_note,
        }


class ApprovalManager:
    """Tracks tool calls paused for human sign-off, across runs.

    Requests are held in a plain dict keyed by ``(run_id, event_id)`` —
    fast, and sufficient for a manager that lives and dies with a single
    process. Pass ``db_path`` to back that dict with a SQLite file instead:
    every :meth:`request` and :meth:`resolve` is written through to it, and
    a manager constructed later (a restarted process, or a second one
    pointed at the same file) loads every row — pending and resolved
    alike — back on construction, so a pause survives a restart and can be
    resolved by a process other than the one that recorded it. Without
    ``db_path`` (the default), nothing changes from before this existed:
    an in-memory-only manager that does not survive its process.
    """

    def __init__(
        self,
        log: Optional[EventLog] = None,
        *,
        db_path: Optional[PathLike] = None,
    ) -> None:
        """Create a manager.

        Args:
            log: Default event log to record decisions to. Runs each have
                their own log, so :meth:`resolve` also takes one per call.
            db_path: SQLite file to persist every request and decision to.
                Omitted (the default) keeps this manager in-memory only,
                exactly as before persistence existed. The file (and its
                parent directories) is created on first use if it does not
                already exist; an existing one's rows are loaded
                immediately, before this constructor returns.
        """
        self.log = log
        self.db_path = Path(db_path) if db_path is not None else None
        self._pending: dict[tuple[str, str], PendingApproval] = {}
        self._lock = threading.Lock()
        self._conn: Optional[sqlite3.Connection] = (
            self._open_db() if self.db_path is not None else None
        )
        if self._conn is not None:
            self._load_from_db()

    # -- persistence ---------------------------------------------------

    def _open_db(self) -> sqlite3.Connection:
        assert self.db_path is not None
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        # check_same_thread=False: Orchestrator shares one ApprovalManager
        # across concurrently-running nodes' threads; self._lock is what
        # actually serializes access to the connection.
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS approvals (
                run_id TEXT NOT NULL,
                event_id TEXT NOT NULL,
                tool_name TEXT NOT NULL,
                params TEXT NOT NULL,
                agent_name TEXT NOT NULL,
                requested_at TEXT NOT NULL,
                approved INTEGER,
                resolver_note TEXT NOT NULL,
                resolved_at TEXT,
                PRIMARY KEY (run_id, event_id)
            )
            """
        )
        conn.commit()
        return conn

    def _load_from_db(self) -> None:
        """Populate `_pending` from every row already on disk."""
        assert self._conn is not None
        with self._lock:
            rows = self._conn.execute(
                "SELECT run_id, event_id, tool_name, params, agent_name, "
                "requested_at, approved, resolver_note, resolved_at "
                "FROM approvals"
            ).fetchall()
        for (
            run_id,
            event_id,
            tool_name,
            params,
            agent_name,
            requested_at,
            approved,
            resolver_note,
            resolved_at,
        ) in rows:
            self._pending[(run_id, event_id)] = PendingApproval(
                run_id=run_id,
                event_id=event_id,
                tool_name=tool_name,
                params=json.loads(params),
                agent_name=agent_name,
                requested_at=datetime.fromisoformat(requested_at),
                approved=None if approved is None else bool(approved),
                resolver_note=resolver_note,
                resolved_at=(
                    None if resolved_at is None else datetime.fromisoformat(resolved_at)
                ),
            )

    def _persist(self, pending: PendingApproval) -> None:
        """Write one request's current state to disk, insert or update."""
        if self._conn is None:
            return
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO approvals (
                    run_id, event_id, tool_name, params, agent_name,
                    requested_at, approved, resolver_note, resolved_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id, event_id) DO UPDATE SET
                    approved=excluded.approved,
                    resolver_note=excluded.resolver_note,
                    resolved_at=excluded.resolved_at
                """,
                (
                    pending.run_id,
                    pending.event_id,
                    pending.tool_name,
                    json.dumps(pending.params, default=str),
                    pending.agent_name,
                    pending.requested_at.isoformat(),
                    None if pending.approved is None else int(pending.approved),
                    pending.resolver_note,
                    (
                        None
                        if pending.resolved_at is None
                        else pending.resolved_at.isoformat()
                    ),
                ),
            )
            self._conn.commit()

    def close(self) -> None:
        """Close the SQLite connection, if this manager has one.

        A no-op for a manager built without `db_path`. Safe to call more
        than once.
        """
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def request(
        self,
        run_id: str,
        event_id: str,
        tool_name: str,
        params: dict[str, Any],
        *,
        agent_name: str = "",
    ) -> PendingApproval:
        """Record a tool call as awaiting approval.

        Args:
            run_id: Run that paused.
            event_id: Id of the ``APPROVAL_REQUESTED`` event.
            tool_name: Tool awaiting approval.
            params: Arguments it would be called with.
            agent_name: Agent that requested it.

        Returns:
            The stored request.
        """
        pending = PendingApproval(
            run_id=run_id,
            event_id=event_id,
            tool_name=tool_name,
            params=dict(params),
            agent_name=agent_name,
        )
        self._pending[(run_id, event_id)] = pending
        self._persist(pending)
        return pending

    def get(self, run_id: str, event_id: str) -> Optional[PendingApproval]:
        """Return a request by its handle, resolved or not.

        Args:
            run_id: Run the request belongs to.
            event_id: Id of the ``APPROVAL_REQUESTED`` event.

        Returns:
            The request, or ``None`` if there is no such handle.
        """
        return self._pending.get((run_id, event_id))

    def list_pending(
        self, run_id: Optional[str] = None
    ) -> list[PendingApproval]:
        """Return every request still awaiting a decision.

        Args:
            run_id: Restrict to one run. When omitted, requests from every
                run are returned — the queue a human reviewer works from.

        Returns:
            Unresolved requests, oldest first.
        """
        pending = [
            request
            for request in self._pending.values()
            if request.is_pending
            and (run_id is None or request.run_id == run_id)
        ]
        return sorted(pending, key=lambda request: request.requested_at)

    def resolve(
        self,
        run_id: str,
        event_id: str,
        approved: bool,
        resolver_note: str = "",
        *,
        log: Optional[EventLog] = None,
    ) -> Event:
        """Approve or deny a pending request and record the decision.

        Args:
            run_id: Run the request belongs to.
            event_id: Id of the ``APPROVAL_REQUESTED`` event.
            approved: The decision.
            resolver_note: Why, for the audit trail.
            log: Event log to append the decision to. Falls back to the
                manager's own log; when neither is set the event is
                returned without being recorded.

        Returns:
            The ``APPROVAL_GRANTED`` or ``APPROVAL_DENIED`` event.

        Raises:
            KeyError: If no such request exists.
            ValueError: If the request was already resolved. Re-deciding
                would let a denied call be quietly approved afterwards.
        """
        request = self._pending.get((run_id, event_id))
        if request is None:
            raise KeyError(
                f"No approval request for run {run_id!r} event {event_id!r}."
            )
        if not request.is_pending:
            raise ValueError(
                f"Approval for {request.tool_name!r} in run {run_id!r} was "
                f"already resolved (approved={request.approved})."
            )

        request.approved = approved
        request.resolver_note = resolver_note
        request.resolved_at = datetime.now(timezone.utc)
        self._persist(request)

        event = Event(
            type=(
                EventType.APPROVAL_GRANTED
                if approved
                else EventType.APPROVAL_DENIED
            ),
            agent_name=request.agent_name,
            payload=request.to_payload(),
            parent_event_id=event_id,
            run_id=run_id,
        )

        destination = log if log is not None else self.log
        if destination is not None:
            destination.append(event)
        return event

    def __len__(self) -> int:
        """Number of tracked requests, resolved and pending alike."""
        return len(self._pending)

    def __repr__(self) -> str:
        return f"ApprovalManager(pending={len(self.list_pending())})"
