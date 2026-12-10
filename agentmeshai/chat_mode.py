"""Chat mode: `compy chat` — an interactive, persistent REPL.

Unlike task/scan/fix mode, this is not one run to completion — it is the
same single-agent loop (:class:`~agentmeshai.agent.Agent`, Step 4's
engine) wrapped in a session that keeps the conversation going across
turns. :meth:`~agentmeshai.agent.Agent.run_turn` and
:meth:`~agentmeshai.agent.Agent.resume_turn` are what make this possible
without reimplementing the loop here: they operate on a live, in-memory
message list that persists across calls, rather than ``run``/``resume``'s
normal one-run-at-a-time, reconstruct-from-events model.

Conversation history is kept in memory only, unless a caller explicitly
supplies ``event_log_path`` — recording is opt-in, not automatic, exactly
like every other mode in this repository.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Union

from .agent import Agent
from .context_compression import ContextOptimizer
from .event_log import EventLog
from .guardrails import BudgetExceededError, BudgetGuard
from .mcp_integration import MCPToolset
from .memory import append_memory_note, build_system_prompt
from .models import AgentConfig, EventType, RunState, RunStatus
from .registry import ToolRegistry
from .router import ModelRouter
from .tools import register_default_tools

__all__ = [
    "DEFAULT_MAX_COST_USD",
    "DEFAULT_MAX_STEPS",
    "DEFAULT_MAX_WALL_CLOCK_SECONDS",
    "DEFAULT_MODEL",
    "DEFAULT_SESSION_MAX_COST_USD",
    "DEFAULT_SESSION_MAX_TURNS",
    "DEFAULT_SESSION_MAX_WALL_CLOCK_SECONDS",
    "ChatSession",
    "ChatSessionSummary",
    "PendingChatApproval",
]

DEFAULT_MODEL = "claude-sonnet-5"

#: Sane defaults for a chat session — generous, since a session may run
#: many turns; still a hard ceiling, not a substitute for one.
DEFAULT_MAX_COST_USD = 2.0
DEFAULT_MAX_STEPS = 30
DEFAULT_MAX_WALL_CLOCK_SECONDS = 600.0

#: Session-wide ceilings, on top of the per-turn ones above. A framework
#: budget ceiling (`AgentConfig`'s) is inherently per-run, so it alone
#: cannot bound a whole multi-turn session — these are checked against
#: the session's own cumulative totals before each new turn starts,
#: reusing the same `BudgetGuard` a single run's ceilings go through.
#: Generous enough not to interrupt an ordinary session; still a hard
#: ceiling, not a substitute for one. Override for a genuinely
#: long-running session.
DEFAULT_SESSION_MAX_COST_USD = 20.0
DEFAULT_SESSION_MAX_TURNS = 200
DEFAULT_SESSION_MAX_WALL_CLOCK_SECONDS = 4 * 3600.0

SYSTEM_PROMPT = (
    "You are a coding assistant in an interactive chat session with a "
    "developer. You have read_file, write_file, apply_patch, run_command, "
    "glob_files, and search_text, sandboxed to the project directory — "
    "prefer glob_files/search_text over run_command for finding files or "
    "text. You also have web_fetch, read-only and not sandboxed, for "
    "reading documentation, an API reference, or an issue page when that "
    "would help, and read_image to see a screenshot, diagram, or UI "
    "mockup in the project directly if the developer references one. If "
    "this project is a git repository, you also have git_status/"
    "git_diff/git_log (read-only), git_add/git_commit, git_branch, and "
    "git_push — check git_status if you need to know the current branch "
    "or whether there are uncommitted changes, and stage/commit "
    "explicitly (git_add specific files, never everything) rather than "
    "assuming what should be included. Conversation history persists "
    "across turns, so you can refer back to earlier exchanges. The "
    "developer may redirect or interrupt what you were doing at any "
    "point — follow their latest message rather than a plan from a few "
    "turns ago, if the two conflict."
)


@dataclass
class PendingChatApproval:
    """A gated tool call the session paused on, mid-turn.

    Not just ``apply_patch`` — any gated tool can pause a turn, including
    an untrusted MCP server's tool (see ``mcp_toolset``, gated by
    default). ``path``/``diff`` are kept as convenience properties over
    ``params`` for the ``apply_patch`` case specifically, since that was
    this dataclass's original (and still most common) shape; an
    ``approve_fn`` handling other tools should branch on ``tool_name``
    and read ``params`` directly instead.

    Attributes:
        tool_use_id: Internal id of the gated call.
        tool_name: Name of the gated tool, e.g. ``"apply_patch"`` or an
            MCP tool's registered name (``mcp__<server>__<tool>``).
        params: The call's raw arguments, whatever shape that tool takes.
        reasoning: The model's own text alongside the gated call, if it
            included any.
    """

    tool_use_id: str
    tool_name: str
    params: dict[str, Any]
    reasoning: str

    @property
    def path(self) -> str:
        """``params["path"]`` — meaningful for ``apply_patch``/``write_file``."""
        return self.params.get("path", "")

    @property
    def diff(self) -> str:
        """``params["diff"]`` — meaningful for ``apply_patch`` specifically."""
        return self.params.get("diff", "")


@dataclass
class ChatSessionSummary:
    """A session's cumulative totals — printed on exit or via ``/cost``.

    Attributes:
        turns: How many user messages have been sent so far.
        files_touched: Distinct paths successfully modified via
            ``write_file``/``apply_patch``, in the order first touched —
            a rejected or failed call is never counted.
        total_input_tokens: Summed across every model call the session
            has made so far.
        total_output_tokens: As above.
        total_cost_usd: This session's running total (an estimate, not a
            billed amount).
        duration_seconds: Wall-clock time since the session started.
        session_budget_exceeded: Set to the reason once a session-wide
            ceiling (cost, turns, or wall-clock — see
            ``ChatSession.session_max_*``) has been reached; ``None``
            while the session is still within all of them. Reported
            plainly rather than left for a caller to notice on their own,
            the same way task mode reports a hit per-run budget.
    """

    turns: int
    files_touched: list[str]
    total_input_tokens: int
    total_output_tokens: int
    total_cost_usd: float
    duration_seconds: float
    session_budget_exceeded: Optional[str] = None


def _extract_pending_approval(state: RunState) -> Optional[PendingChatApproval]:
    """Read the tool name, params, and any co-occurring reasoning off a
    paused turn — whatever tool it gated, not just ``apply_patch``.

    A similar reconstruction to what :mod:`agentmeshai.fix_mode` does for
    its own findings — kept as a separate, small copy here rather than a
    shared import, since the two modules' pending-approval shapes differ
    (fix mode's carries no ``tool_use_id`` a caller needs; a chat session
    has no finding to attach one to).
    """
    events = sorted(state.events, key=lambda e: e.seq or 0)
    approval = next(
        (e for e in reversed(events) if e.type is EventType.APPROVAL_REQUESTED),
        None,
    )
    if approval is None:
        return None

    by_id = {e.id: e for e in events}
    call_event = by_id.get(approval.parent_event_id or "")
    tool_use_id = call_event.payload.get("tool_use_id", "") if call_event else ""
    tool_name = approval.payload.get("tool_name", "")
    params = approval.payload.get("params") or {}

    reasoning = ""
    for event in events:
        if event.type is not EventType.LLM_CALL or event.payload.get("phase") != "response":
            continue
        content = (event.payload.get("response") or {}).get("content") or []
        tool_use_ids = {b.get("id") for b in content if b.get("type") == "tool_use"}
        if tool_use_id in tool_use_ids:
            reasoning = "\n".join(
                b.get("text", "") for b in content if b.get("type") == "text"
            )
            break

    return PendingChatApproval(
        tool_use_id=tool_use_id,
        tool_name=tool_name,
        params=params,
        reasoning=reasoning,
    )


class ChatSession:
    """A persistent, multi-turn coding session.

    Attributes:
        messages: The live conversation so far — every user/assistant/tool
            exchange, across every turn. Mutated in place by
            :meth:`send`; read it directly if you need the raw history.
        agent: The underlying `Agent` every turn runs through.
    """

    def __init__(
        self,
        project_root: Union[str, Path],
        *,
        client: Any = None,
        router: Optional[ModelRouter] = None,
        context_optimizer: Optional[ContextOptimizer] = None,
        model: Optional[str] = None,
        auto_approve: bool = False,
        max_cost_usd: float = DEFAULT_MAX_COST_USD,
        max_steps: int = DEFAULT_MAX_STEPS,
        max_wall_clock_seconds: float = DEFAULT_MAX_WALL_CLOCK_SECONDS,
        session_max_cost_usd: Optional[float] = DEFAULT_SESSION_MAX_COST_USD,
        session_max_turns: Optional[int] = DEFAULT_SESSION_MAX_TURNS,
        session_max_wall_clock_seconds: Optional[
            float
        ] = DEFAULT_SESSION_MAX_WALL_CLOCK_SECONDS,
        event_log_path: Optional[Union[str, Path]] = None,
        time_fn: Callable[[], float] = time.monotonic,
        stream_callback: Optional[Callable[[str], None]] = None,
        confine_command_paths: bool = False,
        mcp_toolset: Optional[MCPToolset] = None,
    ) -> None:
        """Start a session.

        Args:
            project_root: Directory the file-editing/shell tools are
                sandboxed to. If it has a ``COMPY.md`` file, its content
                is prepended to the system prompt — see
                :mod:`agentmeshai.memory` and this session's own
                `remember()`.
            client: Anthropic client for the direct (non-routed) path.
            router: Enables model routing for this session. Omitted (the
                default) means the agent talks directly to `client`.
            context_optimizer: Enables tool-result compression for this
                session. Omitted (the default) means every tool result
                goes to the model untouched.
            model: Model to use, with the same semantics as the other
                modes (forces `AgentConfig.model` directly with no
                router; forces `model_override` over the router's
                default with one).
            auto_approve: Skip the approval prompt for `apply_patch` for
                this whole session (task-mode-style autonomy). Off by
                default — the default is a real prompt before every
                patch, per the build sequence's own instruction.
            max_cost_usd, max_steps, max_wall_clock_seconds: Per-turn
                budget ceilings — each turn gets a fresh allowance, since
                the framework's own `AgentConfig` ceilings are inherently
                per-run.
            session_max_cost_usd, session_max_turns,
                session_max_wall_clock_seconds: Session-wide ceilings on
                top of the per-turn ones, checked against the session's
                own cumulative totals before each new turn starts. `None`
                disables that particular ceiling. Once any one is
                reached, this and every later `send()` call returns
                immediately with `status=RunStatus.BUDGET_EXCEEDED`
                rather than starting another turn — see `send()`.
            event_log_path: JSONL file to record every turn's events to.
                Omitted (the default) means the session is held in memory
                only — recording is opt-in, not automatic.
            time_fn: Clock used for `summary().duration_seconds`,
                injectable for tests.
            stream_callback: When set, called with each text delta as a
                turn's answer arrives, for a live-typing UI (`compy chat`'s
                CLI is the intended caller, via its `--stream` flag).
                Omitted (the default) means a turn's text arrives all at
                once when `send()` returns, exactly as before streaming
                existed. Only applies without `router` configured — see
                `Agent`'s own `stream_callback` for why.
            confine_command_paths: Passed through to
                :func:`~agentmeshai.tools.register_default_tools` — see
                `task_mode.run_task`'s matching argument.
            mcp_toolset: An already-connected
                :class:`~agentmeshai.mcp_integration.MCPToolset` (built
                and `.connect()`-ed by the caller — a CLI, typically),
                whose tools are registered onto this session's registry.
                Every tool from a server not marked `trusted` in its
                settings is added to `requires_approval_for`,
                independent of `auto_approve` — an external server is a
                different trust decision than "auto-approve my own file
                edits," kept separate on purpose. This session does not
                own the toolset's lifecycle: the caller is responsible
                for calling `mcp_toolset.close()` once the session ends
                (`ChatSession.close()` does not close it either, for the
                same reason — a toolset the caller connected may outlive
                one session).
        """
        registry = ToolRegistry()
        _, _, _, _, _, git = register_default_tools(
            registry, project_root, confine_command_paths=confine_command_paths
        )
        if mcp_toolset is not None:
            mcp_toolset.register(registry)

        self.config = AgentConfig(
            name="chat",
            model=model or DEFAULT_MODEL,
            system_prompt=build_system_prompt(SYSTEM_PROMPT, project_root),
            max_steps=max_steps,
            max_cost_usd=max_cost_usd,
            max_wall_clock_seconds=max_wall_clock_seconds,
            requires_approval_for=(
                ([] if auto_approve else ["apply_patch"])
                + (mcp_toolset.gated_tool_names if mcp_toolset is not None else [])
                + (git.gated_tool_names if git is not None else [])
            ),
            model_override=model if router is not None else None,
        )
        self.agent = Agent(
            self.config,
            registry,
            client=client,
            router=router,
            context_optimizer=context_optimizer,
            stream_callback=stream_callback,
        )
        self.project_root = Path(project_root)
        self.messages: list[dict[str, Any]] = []
        self.log = EventLog(path=event_log_path, run_id="chat-session")
        self.turn_count = 0
        self.files_touched: list[str] = []
        self._files_touched_seen: set[str] = set()
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_cost_usd = 0.0
        self._time_fn = time_fn
        self.started_at = time_fn()

        self.session_budget_guard = BudgetGuard(
            max_cost_usd=session_max_cost_usd,
            max_steps=session_max_turns,
            max_wall_clock_seconds=session_max_wall_clock_seconds,
        )
        # Sticky once set: a session that has hit a ceiling stays refused
        # rather than being re-checked (and possibly passing again) on a
        # later, cheaper turn.
        self.session_budget_exceeded: Optional[BudgetExceededError] = None

    def send(
        self,
        user_message: str,
        *,
        approve_fn: Optional[Callable[[PendingChatApproval], bool]] = None,
        cancel_check: Optional[Callable[[], Optional[str]]] = None,
    ) -> RunState:
        """Send one user turn and run it to completion (resolving any pauses).

        Args:
            user_message: What the user said.
            approve_fn: Called once per `apply_patch` pause this turn
                hits — there can be more than one, unlike fix mode's
                one-per-finding limit, since a human is actively present
                in a chat session to keep answering. Required unless the
                session was built with `auto_approve=True`; a pause with
                no `approve_fn` given is treated as a rejection rather
                than left hanging.
            cancel_check: Consulted before every step this turn takes —
                see `Agent._run_loop`'s own docstring for exactly when
                and how. Returning a message mid-turn stops the turn
                early with `status=RunStatus.INTERRUPTED` and that
                message on `pending_message`, rather than waiting for
                the turn to reach a normal stopping point on its own.
                Omit (the default) for a turn that can't be interrupted,
                exactly as before this parameter existed — this session
                does not start the next turn itself either way; that is
                the caller's job (see `agentmeshai.cli._run_chat`).

        Returns:
            This turn's final state, after resolving every pause it hit
            (or stopping early on `cancel_check`). If a session-wide
            ceiling (cost, turns, or wall-clock) has been reached — by
            this call or an earlier one — no turn is attempted at all:
            the returned state has `status=RunStatus.BUDGET_EXCEEDED` and
            `final_answer=None`, reported plainly rather than silently
            ignored. See `session_budget_exceeded` for the reason.
        """
        if self.session_budget_exceeded is None:
            try:
                self.session_budget_guard.check(
                    self.total_cost_usd,
                    self.turn_count,
                    self._time_fn() - self.started_at,
                )
            except BudgetExceededError as err:
                self.session_budget_exceeded = err

        if self.session_budget_exceeded is not None:
            return RunState(
                goal=user_message,
                status=RunStatus.BUDGET_EXCEEDED,
                run_id=f"turn-{self.turn_count + 1}-refused",
            )

        self.turn_count += 1
        run_id = f"turn-{self.turn_count}"
        state = self.agent.run_turn(
            self.messages,
            user_message,
            run_id=run_id,
            event_log=self.log,
            cancel_check=cancel_check,
        )

        while state.status is RunStatus.WAITING_APPROVAL:
            pending = _extract_pending_approval(state)
            approved = (
                bool(approve_fn(pending))
                if approve_fn is not None and pending is not None
                else False
            )
            state = self.agent.resume_turn(
                self.messages,
                state,
                approved=approved,
                event_log=self.log,
                cancel_check=cancel_check,
            )

        self._accumulate(state)
        return state

    def remember(self, note: str) -> Path:
        """Append `note` to this project's `COMPY.md` (see
        `agentmeshai.memory`) — the `/remember` chat command's engine.

        Only ever called in direct response to the developer's own
        `/remember <note>`, never by the model deciding for itself —
        see `memory.append_memory_note`'s own docstring for why.

        Takes effect starting with this *same* session's next turn:
        `self.config` (the exact `AgentConfig` the underlying `Agent`
        holds, not a copy) has its `system_prompt` rebuilt from the
        just-updated `COMPY.md` right here, and `Agent` reads
        `config.system_prompt` fresh on every model call — no session
        restart needed to see a note you just asked it to remember.

        Returns:
            The path written to.
        """
        path = append_memory_note(self.project_root, note)
        self.config.system_prompt = build_system_prompt(SYSTEM_PROMPT, self.project_root)
        return path

    def _accumulate(self, state: RunState) -> None:
        """Fold one turn's events into the session's running totals."""
        results_by_tool_use_id: dict[Optional[str], Any] = {}
        for event in state.events:
            if event.type is EventType.TOOL_RESULT:
                results_by_tool_use_id[event.payload.get("tool_use_id")] = event
            elif (
                event.type is EventType.LLM_CALL
                and event.payload.get("phase") == "response"
            ):
                self.total_input_tokens += event.payload.get("input_tokens", 0)
                self.total_output_tokens += event.payload.get("output_tokens", 0)

        for event in state.events:
            if event.type is not EventType.TOOL_CALL:
                continue
            if event.payload.get("tool_name") not in ("write_file", "apply_patch"):
                continue
            result_event = results_by_tool_use_id.get(event.payload.get("tool_use_id"))
            if result_event is None:
                continue
            if (result_event.payload.get("response") or {}).get("error"):
                continue  # failed or denied — never actually touched
            path = (event.payload.get("params") or {}).get("path")
            if path and path not in self._files_touched_seen:
                self._files_touched_seen.add(path)
                self.files_touched.append(path)

        self.total_cost_usd += state.total_cost_usd

    def summary(self) -> ChatSessionSummary:
        """This session's cumulative totals so far."""
        return ChatSessionSummary(
            turns=self.turn_count,
            files_touched=list(self.files_touched),
            total_input_tokens=self.total_input_tokens,
            total_output_tokens=self.total_output_tokens,
            total_cost_usd=self.total_cost_usd,
            duration_seconds=self._time_fn() - self.started_at,
            session_budget_exceeded=(
                str(self.session_budget_exceeded)
                if self.session_budget_exceeded is not None
                else None
            ),
        )
