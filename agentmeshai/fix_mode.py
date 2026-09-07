"""Fix mode: `compy fix <finding-id>` / `compy fix --all --file <path>`.

The same single-agent tool-use loop task mode uses, one finding at a
time, with `apply_patch` marked as requiring approval — the fix is
proposed, never applied, until a human says so. This module builds no
confirmation mechanism of its own: it pauses and resumes through
:class:`~agentmeshai.agent.Agent`'s existing approval gate exactly as
designed (see ``docs/guardrails.md`` and ``docs/agent.md``), the same
pause/resume other approval-gated flows in this framework already use.

Findings are read from ``findings.json``, the machine-readable output
:mod:`agentmeshai.scan_mode` produces — fix mode is that file's consumer.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Union

from .agent import Agent
from .context_compression import ContextOptimizer
from .mcp_integration import MCPToolset
from .models import AgentConfig, Event, EventType, RunState, RunStatus
from .registry import ToolRegistry
from .router import ModelRouter
from .scan_mode import Finding
from .tools import register_default_tools

__all__ = [
    "DEFAULT_MAX_COST_USD",
    "DEFAULT_MAX_STEPS",
    "DEFAULT_MAX_WALL_CLOCK_SECONDS",
    "DEFAULT_MODEL",
    "FixResult",
    "FixSummary",
    "PendingPatch",
    "fix_finding",
    "load_findings",
    "run_fix",
]

DEFAULT_MODEL = "claude-sonnet-5"

#: Sane defaults for fixing one finding — a small, focused task.
DEFAULT_MAX_COST_USD = 1.0
DEFAULT_MAX_STEPS = 10
DEFAULT_MAX_WALL_CLOCK_SECONDS = 180.0

SYSTEM_PROMPT = (
    "You are fixing one specific code-review finding. You have "
    "read_file, write_file, apply_patch, run_command, glob_files, "
    "search_text, web_fetch (read-only, for checking documentation or "
    "an advisory if that would help), and read_image (read-only, to see "
    "a screenshot or diagram directly if one is relevant), sandboxed to "
    "the project directory (web_fetch excepted, by nature). If this "
    "project is a git repository, you also have git_status/git_diff/"
    "git_log (read-only), git_add/git_commit, git_branch, and git_push "
    "— committing the fix is optional here, not expected of every "
    "finding. Read the file first (glob_files/search_text if you need "
    "to check something elsewhere before deciding on the fix). Propose "
    "exactly one "
    "apply_patch call for the smallest correct fix — briefly explain "
    "your reasoning as text in the same turn as that call, since a "
    "human will review both before deciding whether to approve it. "
    "After it is applied, run any relevant tests with run_command to "
    "confirm the fix, then report the result. If you believe the "
    "finding is not real or not worth fixing, say so in text instead of "
    "calling apply_patch."
)


@dataclass
class PendingPatch:
    """The gated call a run paused on, shown to a human before it applies.

    Almost always ``apply_patch`` — fix mode's whole reason for
    existing — but can be an untrusted MCP server's tool instead, if one
    is configured (see ``mcp_toolset``): the model might reasonably want
    to check something elsewhere before proposing its one patch. ``path``/
    ``diff`` are convenience properties over ``params`` for the
    ``apply_patch`` case specifically; an ``approve_fn`` handling another
    tool should branch on ``tool_name`` and read ``params`` directly.

    Attributes:
        tool_use_id: Anthropic content-block id of the gated call — used
            internally to find its outcome after resuming, not generally
            needed by an ``approve_fn``.
        tool_name: Name of the gated tool — ``"apply_patch"``, or an MCP
            tool's registered name (``mcp__<server>__<tool>``).
        params: The call's raw arguments, whatever shape that tool takes.
        reasoning: The model's own text alongside the gated call, if it
            included any — empty when it didn't, despite being asked to.
    """

    tool_use_id: str
    tool_name: str
    params: dict[str, Any]
    reasoning: str

    @property
    def path(self) -> str:
        """``params["path"]`` — meaningful for ``apply_patch`` specifically."""
        return self.params.get("path", "")

    @property
    def diff(self) -> str:
        """``params["diff"]`` — meaningful for ``apply_patch`` specifically."""
        return self.params.get("diff", "")


@dataclass
class FixResult:
    """The outcome of attempting to fix one finding.

    Attributes:
        finding_id: Which finding this is.
        outcome: ``"fixed"`` (approved, applied, and nothing checked
            after it failed), ``"skipped"`` (rejected — nothing was
            modified), or ``"failed"`` (approved but the patch conflicted,
            a test failed afterward, the model never proposed a patch at
            all, or the run ended some other way than cleanly completing).
        detail: A human-readable explanation of the outcome.
        approved: Whether the patch was approved — ``None`` if the run
            never actually paused for approval (no patch was proposed).
        diff: The patch that was proposed, if any — present regardless
            of ``outcome``, so a caller can show what was (or would have
            been) applied.
    """

    finding_id: str
    outcome: str
    detail: str
    approved: Optional[bool]
    diff: Optional[str] = None


@dataclass
class FixSummary:
    """Every finding fix mode attempted, in order."""

    results: list[FixResult] = field(default_factory=list)

    @property
    def fixed(self) -> list[FixResult]:
        return [r for r in self.results if r.outcome == "fixed"]

    @property
    def skipped(self) -> list[FixResult]:
        return [r for r in self.results if r.outcome == "skipped"]

    @property
    def failed(self) -> list[FixResult]:
        return [r for r in self.results if r.outcome == "failed"]


def load_findings(path: Union[str, Path]) -> list[Finding]:
    """Load findings from a ``findings.json`` file (see `scan_mode.py`)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return [Finding(**item) for item in data]


def _extract_pending_patch(state: RunState) -> Optional[PendingPatch]:
    """Read the diff, path, and any co-occurring reasoning off a paused run.

    Mirrors the reconstruction `Agent.resume` itself does internally
    (matching a gated tool_use back to the assistant turn that produced
    it) — kept separate here since fix mode needs to *show* this to a
    human, not just rebuild the conversation.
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

    return PendingPatch(
        tool_use_id=tool_use_id,
        tool_name=approval.payload.get("tool_name", ""),
        params=params,
        reasoning=reasoning,
    )


def _classify_outcome(
    resumed: RunState, approved: bool, pending: PendingPatch
) -> tuple[str, str]:
    """Turn a resumed run's events into an outcome + human-readable detail.

    ``pending`` is the call fix mode paused on and just resolved — almost
    always ``apply_patch``, but can be an MCP tool's call instead if one
    was gated too. Only the ``apply_patch`` case can ever be classified
    ``"fixed"``: ``apply_patch`` is unconditionally gated regardless of
    what else is, so reaching ``COMPLETE`` after resolving a *different*
    gated call means apply_patch was never actually proposed in this run
    (it would have paused again, caught below, if it had been) — a real
    distinction now that gating isn't apply_patch-only, reported plainly
    rather than mistaken for a successful fix. The post-fix test-failure
    check is skipped for the same reason: there is no fix yet to have
    broken anything.
    """
    if not approved:
        return "skipped", "Rejected — no changes were made."

    events = sorted(resumed.events, key=lambda e: e.seq or 0)
    results_by_tool_use_id = {
        e.payload.get("tool_use_id"): e for e in events if e.type is EventType.TOOL_RESULT
    }

    gated_result = results_by_tool_use_id.get(pending.tool_use_id)
    if gated_result is not None:
        error = (gated_result.payload.get("response") or {}).get("error")
        if error:
            if pending.tool_name == "apply_patch":
                return "failed", f"Patch conflict: {error}"
            return "failed", f"{pending.tool_name!r} call failed: {error}"
    gated_seq = gated_result.seq or 0 if gated_result is not None else 0

    if pending.tool_name == "apply_patch":
        failing_commands: list[tuple[Optional[str], Any]] = []
        for event in events:
            if not (
                event.type is EventType.TOOL_CALL
                and event.payload.get("tool_name") == "run_command"
                and (event.seq or 0) > gated_seq
            ):
                continue
            result_event = results_by_tool_use_id.get(event.payload.get("tool_use_id"))
            if result_event is None:
                continue
            result = (result_event.payload.get("response") or {}).get("result")
            if isinstance(result, dict) and result.get("returncode") not in (0, None):
                failing_commands.append(
                    (event.payload.get("params", {}).get("cmd"), result.get("returncode"))
                )
        if failing_commands:
            return "failed", f"Test(s) failed after applying the fix: {failing_commands}"

    if resumed.status is RunStatus.COMPLETE:
        if pending.tool_name == "apply_patch":
            return "fixed", resumed.final_answer or "Patch applied."
        return "failed", (
            "The gated call was approved, but the model never actually "
            "proposed a patch afterward."
        )
    if resumed.status is RunStatus.WAITING_APPROVAL:
        return (
            "failed",
            "A second gated call was made; fix mode only handles one "
            "approval per finding.",
        )
    return "failed", f"Run ended as {resumed.status.value} after applying the fix."


def fix_finding(
    finding: Finding,
    project_root: Union[str, Path],
    *,
    approve_fn: Callable[[Finding, PendingPatch], bool],
    client: Any = None,
    router: Optional[ModelRouter] = None,
    context_optimizer: Optional[ContextOptimizer] = None,
    model: Optional[str] = None,
    max_cost_usd: float = DEFAULT_MAX_COST_USD,
    max_steps: int = DEFAULT_MAX_STEPS,
    max_wall_clock_seconds: float = DEFAULT_MAX_WALL_CLOCK_SECONDS,
    event_log_path: Optional[Union[str, Path]] = None,
    confine_command_paths: bool = False,
    mcp_toolset: Optional[MCPToolset] = None,
) -> FixResult:
    """Propose and, if approved, apply a fix for one finding.

    Args:
        finding: The finding to fix.
        project_root: Directory the file-editing/shell tools are
            sandboxed to.
        approve_fn: Called with ``(finding, PendingPatch)`` once the run
            pauses on a gated call — almost always ``apply_patch``, but
            can be an MCP tool's call instead (see ``mcp_toolset``);
            return ``True`` to approve, ``False`` to reject. Never called
            more than once per finding — fix mode handles exactly one
            approval decision per finding, whatever tool it turns out to
            gate.
        client: Anthropic client for the direct (non-routed) path.
        router: Enables model routing. Omitted (the default) means the
            agent talks directly to ``client``.
        context_optimizer: Enables tool-result compression. Omitted (the
            default) means every tool result goes to the model untouched.
        model: Model to use, with the same semantics as task/scan mode.
        max_cost_usd: Hard USD ceiling for this one finding.
        max_steps: Hard ceiling on reasoning/tool-call steps.
        max_wall_clock_seconds: Hard ceiling on wall-clock run time.
        event_log_path: JSONL file to record this finding's fix to.
        confine_command_paths: Passed through to
            :func:`~agentmeshai.tools.register_default_tools` — see
            ``task_mode.run_task``'s matching argument.
        mcp_toolset: An already-connected
            :class:`~agentmeshai.mcp_integration.MCPToolset` (built,
            `.connect()`-ed, and owned by the caller — a CLI, typically;
            not closed here), whose tools are registered onto this
            finding's own registry. Every tool from a server not marked
            `trusted` is added to `requires_approval_for` alongside
            `apply_patch` — still subject to the one-approval-per-finding
            limit above, so a model that uses a gated MCP tool *and*
            proposes a patch in the same finding only gets the first of
            the two resolved; the second is reported `failed`.
            `register()` is safe to call once per finding's fresh
            registry — see `MCPToolset.register`'s own docstring.

    Returns:
        This finding's outcome — never raises for a rejected or
        conflicting patch; those are ordinary results, not exceptions.
    """
    registry = ToolRegistry()
    _, _, _, _, _, git = register_default_tools(
        registry, project_root, confine_command_paths=confine_command_paths
    )
    if mcp_toolset is not None:
        mcp_toolset.register(registry)

    config = AgentConfig(
        name=f"fix-{finding.id}",
        model=model or DEFAULT_MODEL,
        system_prompt=SYSTEM_PROMPT,
        max_steps=max_steps,
        max_cost_usd=max_cost_usd,
        max_wall_clock_seconds=max_wall_clock_seconds,
        requires_approval_for=(
            ["apply_patch"]
            + (mcp_toolset.gated_tool_names if mcp_toolset is not None else [])
            + (git.gated_tool_names if git is not None else [])
        ),
        model_override=model if router is not None else None,
    )
    agent = Agent(
        config,
        registry,
        client=client,
        event_log_path=event_log_path,
        context_optimizer=context_optimizer,
        router=router,
    )

    goal = (
        f"Fix finding {finding.id} in {finding.file} "
        f"(around line {finding.line_range[0]}-{finding.line_range[1]}): "
        f"{finding.description} Suggested approach: {finding.suggested_fix}"
    )
    state = agent.run(goal, run_id=f"fix-{finding.id}")

    if state.status is not RunStatus.WAITING_APPROVAL:
        detail = (
            "The model did not propose a patch for this finding."
            if state.status is RunStatus.COMPLETE
            else f"Run ended as {state.status.value} before proposing a patch."
        )
        return FixResult(
            finding_id=finding.id, outcome="failed", detail=detail, approved=None
        )

    pending = _extract_pending_patch(state)
    if pending is None:
        # Should not happen — WAITING_APPROVAL implies an APPROVAL_REQUESTED
        # event exists — but never guess at an outcome if it somehow did.
        return FixResult(
            finding_id=finding.id,
            outcome="failed",
            detail="Run paused for approval, but no proposed patch could be read back.",
            approved=None,
        )

    approved = approve_fn(finding, pending)
    resumed = agent.resume(state, approved=approved)
    outcome, detail = _classify_outcome(resumed, approved, pending)

    return FixResult(
        finding_id=finding.id,
        outcome=outcome,
        detail=detail,
        approved=approved,
        diff=pending.diff,
    )


def run_fix(
    findings: list[Finding],
    project_root: Union[str, Path],
    *,
    approve_fn: Callable[[Finding, PendingPatch], bool],
    client: Any = None,
    router: Optional[ModelRouter] = None,
    context_optimizer: Optional[ContextOptimizer] = None,
    model: Optional[str] = None,
    max_cost_usd: float = DEFAULT_MAX_COST_USD,
    max_steps: int = DEFAULT_MAX_STEPS,
    max_wall_clock_seconds: float = DEFAULT_MAX_WALL_CLOCK_SECONDS,
    event_log_path: Optional[Union[str, Path]] = None,
    confine_command_paths: bool = False,
    mcp_toolset: Optional[MCPToolset] = None,
) -> FixSummary:
    """Fix each finding in turn, one independent agent run at a time.

    Args:
        findings: Findings to process, in order.
        project_root: Directory the file-editing/shell tools are
            sandboxed to, shared by every finding's run.
        approve_fn: See `fix_finding` — called once per finding that
            actually proposes a patch.
        client, router, context_optimizer, model: See `fix_finding`,
            shared across every finding.
        max_cost_usd, max_steps, max_wall_clock_seconds: Per-finding
            ceilings (not a total across all findings) — see
            `fix_finding`.
        event_log_path: JSONL file every finding's run is recorded to
            (each finding's run_id is `fix-<finding id>`, so replaying
            one out of a shared file is unambiguous).
        confine_command_paths: See `fix_finding`, shared across every
            finding.
        mcp_toolset: See `fix_finding` — the same already-connected
            toolset is reused across every finding (each still gets its
            own fresh `ToolRegistry`; `MCPToolset.register` is safe to
            call once per finding this way), rather than reconnecting a
            server once per finding.

    Returns:
        Every finding's outcome, in the order given.
    """
    results = [
        fix_finding(
            finding,
            project_root,
            approve_fn=approve_fn,
            client=client,
            router=router,
            context_optimizer=context_optimizer,
            model=model,
            max_cost_usd=max_cost_usd,
            max_steps=max_steps,
            max_wall_clock_seconds=max_wall_clock_seconds,
            event_log_path=event_log_path,
            confine_command_paths=confine_command_paths,
            mcp_toolset=mcp_toolset,
        )
        for finding in findings
    ]
    return FixSummary(results=results)
