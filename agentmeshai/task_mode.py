"""Task mode: a single coding task, start to finish.

``run_task`` is the engine behind the ``compy do "<task description>"`` CLI
command (see :mod:`agentmeshai.cli`): the single-agent tool-use loop
already proven by :class:`~agentmeshai.agent.Agent`, wired to Step 1's
file-editing/shell tools, and optionally Step 2's context optimizer and
Step 3's model router. Nothing here is a new execution mechanism — this
module's job is picking a sane default budget, registering the right
tools against the right project root, and turning the resulting
:class:`~agentmeshai.models.RunState` into a summary a human (or a CLI)
can read.

``plan=True`` (``compy do --plan``) adds one thing on top: a read-only
planning call runs first, its proposed plan is shown to a human via
``plan_approve_fn`` before anything happens, and only on approval does
the execution loop above run at all — seeded with the approved plan as
extra context, not a script it must follow verbatim.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Optional, Union

from .agent import Agent
from .context_compression import ContextOptimizer
from .mcp_integration import MCPToolset
from .memory import build_system_prompt
from .models import AgentConfig, EventType, RunState, RunStatus
from .registry import ToolRegistry
from .router import ModelRouter
from .tools import register_default_tools, register_read_only_tools

__all__ = ["PendingPlan", "TaskSummary", "run_task"]

#: Model used when neither `model` nor a router's own default applies.
DEFAULT_MODEL = "claude-sonnet-5"

#: The "sane default per-task budget" the build sequence asks for.
#: Override any of these per call, or per CLI invocation via a flag.
DEFAULT_MAX_COST_USD = 2.0
DEFAULT_MAX_STEPS = 30
DEFAULT_MAX_WALL_CLOCK_SECONDS = 600.0

#: A small, fixed budget for the read-only planning phase (`plan=True`),
#: layered on top of the execution budget above, not subtracted from it
#: — mirrors `fix_mode`'s own "sane default for a small, focused task".
#: Not yet exposed as its own CLI flag (see `docs/task-mode.md`'s Known
#: Limitations).
DEFAULT_PLAN_MAX_COST_USD = 0.50
DEFAULT_PLAN_MAX_STEPS = 10
DEFAULT_PLAN_MAX_WALL_CLOCK_SECONDS = 120.0

SYSTEM_PROMPT = (
    "You are a coding agent working on a real codebase. Given a task: "
    "explore the repository as needed (glob_files to find files by name, "
    "search_text to search file contents, read_file to read a file; "
    "run_command only for running tests/linters or anything those three "
    "can't do), form a plan, then make your change with apply_patch "
    "(always read_file a file before patching it) or write_file for a "
    "new file. web_fetch can read a URL (documentation, an API "
    "reference, an issue) if that would help, read-only. read_image can "
    "show you a screenshot, diagram, or UI mockup in the project "
    "directly, if one is relevant. If this project is a git repository, "
    "you also have git_status/git_diff/git_log (read-only), git_add/"
    "git_commit, git_branch, and git_push — check git_status first if "
    "you're unsure of the current state; commit your change with a "
    "clear message once it's verified, on a new branch if the task "
    "calls for one, rather than leaving it uncommitted. Run the "
    "project's tests or linters with run_command to confirm your change "
    "is correct before finishing. End with a summary of what you "
    "changed, why, and what you ran to verify it."
)

_PLANNING_SYSTEM_PROMPT = (
    "You are planning a coding task before any change is made. You have "
    "read_file, glob_files, and search_text, sandboxed to the project "
    "directory — read-only; there is no write_file, apply_patch, or "
    "run_command available to you right now. Explore the repository "
    "just enough to understand what the task actually requires, then "
    "respond with ONLY a JSON object (no other text, no markdown code "
    'fence) shaped exactly as: {"summary": "one or two sentences on '
    'your overall approach", "steps": ["first concrete step", "second '
    'concrete step", ...]}. Each step should be a specific, checkable '
    "action (a file to change and what to change in it, a command to "
    "run), not a vague restatement of the task. A human will review "
    "this plan before anything is actually done, so it needs to be "
    "concrete enough to approve or reject on its own merits."
)


@dataclass
class PendingPlan:
    """A plan the read-only planning phase proposed, shown to a human via
    `plan_approve_fn` before any execution happens.

    The same shape `fix_mode.PendingPullRequest` has for `--open-pr`'s
    run-level approval: a plain Python callback checkpoint between two
    independent `Agent.run()` calls, not mediated by `Agent.resume()`'s
    tool-call-gating machinery — this gates whether a second run even
    starts, not a single tool call within one.

    Attributes:
        goal: The original task description the plan was built for.
        summary: The plan's own one-or-two-sentence statement of its
            overall approach.
        steps: Ordered, concrete steps — shown to the human for
            approval, and folded into the execution agent's goal once
            approved (see `_goal_with_plan`).
    """

    goal: str
    summary: str
    steps: list[str]


@dataclass
class TaskSummary:
    """What one task-mode run produced.

    Attributes:
        status: The run's final :class:`~agentmeshai.models.RunStatus`
            value (``"COMPLETE"``, ``"BUDGET_EXCEEDED"``, ``"FAILED"``,
            or ``"WAITING_APPROVAL"``) — or, with ``plan=True`` and a
            human rejecting the proposed plan, ``"PLAN_REJECTED"``: a
            deliberately distinct value, the same way
            ``fix_mode.FixResult.outcome`` draws ``"skipped"`` apart from
            ``"failed"`` — a human saying no isn't a system failure.
        final_answer: The agent's own closing summary, when it completed.
        files_changed: Distinct paths touched via ``write_file`` or
            ``apply_patch``, in the order first touched.
        commands_run: Every ``run_command`` call issued, in order, as
            ``{"cmd": ..., "returncode": ...}``. ``returncode`` is
            ``None`` if the result couldn't be read back (e.g. the tool
            call itself failed before producing one).
        total_input_tokens: Summed across every model call this run made
            — both the planning and execution calls, when ``plan=True``.
        total_output_tokens: Summed across every model call this run made.
        total_cost_usd: This run's own running total, from whichever
            model(s)/provider(s) actually handled it — an estimate, not a
            billed amount (see ``docs/event-log.md``'s own caveat on this).
        budget_exceeded: Whether the run stopped for hitting a budget
            ceiling rather than finishing on its own. When true, this is
            reported, never hidden — the task did not silently continue
            past its limit.
        plan: The plan that was proposed (and, unless rejected or
            unparseable, approved and executed against) — ``None`` unless
            ``plan=True`` was used for this run.
    """

    status: str
    final_answer: Optional[str]
    files_changed: list[str]
    commands_run: list[dict[str, Any]]
    total_input_tokens: int
    total_output_tokens: int
    total_cost_usd: float
    budget_exceeded: bool
    plan: Optional[PendingPlan] = None


def run_task(
    task_description: str,
    project_root: Union[str, Path],
    *,
    client: Any = None,
    router: Optional[ModelRouter] = None,
    context_optimizer: Optional[ContextOptimizer] = None,
    model: Optional[str] = None,
    max_cost_usd: float = DEFAULT_MAX_COST_USD,
    max_steps: int = DEFAULT_MAX_STEPS,
    max_wall_clock_seconds: float = DEFAULT_MAX_WALL_CLOCK_SECONDS,
    event_log_path: Optional[Union[str, Path]] = None,
    run_id: Optional[str] = None,
    confine_command_paths: bool = False,
    mcp_toolset: Optional[MCPToolset] = None,
    auto_approve_gated_calls: bool = False,
    plan: bool = False,
    plan_approve_fn: Optional[Callable[[PendingPlan], bool]] = None,
) -> TaskSummary:
    """Run one task-mode session: explore, edit, verify, summarize.

    Args:
        task_description: What to do, in natural language.
        project_root: Directory the file-editing and shell tools
            (:func:`~agentmeshai.tools.register_default_tools`) are
            sandboxed to. If it has a ``COMPY.md`` file, its content is
            prepended to the system prompt — see
            :mod:`agentmeshai.memory`.
        client: Anthropic client for the direct (non-routed) path.
            Constructed lazily by :class:`~agentmeshai.agent.Agent` when
            omitted and no router is given.
        router: Enables model routing for this task. Omitted (the
            default) means the agent talks directly to ``client``.
        context_optimizer: Enables tool-result compression for this task.
            Omitted (the default) means every tool result goes to the
            model untouched.
        model: Model to use. With no router, this becomes
            ``AgentConfig.model`` directly (defaulting to
            :data:`DEFAULT_MODEL` when omitted). With a router
            configured, this becomes ``AgentConfig.model_override`` —
            forcing this model instead of the router's own default —
            and is left unset (``None``) when omitted, so the router's
            default applies.
        max_cost_usd: Hard USD ceiling for this task — the "sane default
            per-task budget" the build sequence asks for.
        max_steps: Hard ceiling on reasoning/tool-call steps.
        max_wall_clock_seconds: Hard ceiling on wall-clock run time, in
            seconds.
        event_log_path: JSONL file to record this run to, for later
            replay. Recording is skipped when omitted.
        run_id: Id for this run. Generated when omitted.
        confine_command_paths: Passed through to
            :func:`~agentmeshai.tools.register_default_tools` as
            ``confine_command_paths`` — refuses a ``run_command`` call
            whose arguments resolve outside ``project_root``. Off by
            default; see ``CommandRunner.confine_paths`` for exactly what
            this heuristic does and does not catch.
        mcp_toolset: An already-connected
            :class:`~agentmeshai.mcp_integration.MCPToolset` (built,
            `.connect()`-ed, and owned by the caller — a CLI, typically;
            not closed here), whose tools are registered onto this
            task's registry. Every tool from a server not marked
            `trusted` is added to `requires_approval_for`, alongside
            `git_push`/`open_pull_request` if this project is a git
            repository (see :func:`~agentmeshai.tools.register_git_tools`)
            — the only things task mode ever gates, since
            `apply_patch`/`write_file` never are (task mode is meant to
            run unattended). Because nothing is watching to resolve a
            pause interactively, this run auto-resolves any it hits
            itself, using `auto_approve_gated_calls` as a blanket policy
            — see that argument.
        auto_approve_gated_calls: Whether to approve every gated call
            this run makes (an untrusted MCP server's tool — see
            `mcp_toolset` — or `git_push`/`open_pull_request`, if this
            project is a git repository). Off by default: with no human
            to ask, a gated call is denied (the model is told why and
            can continue or explain itself, exactly like any other
            denial), never left unresolved. Set true only once you've
            decided this specific run should trust those calls; mark an
            MCP server `trusted` in its settings instead for a standing
            decision that applies to every run, not just this one —
            there is no equivalent standing-trust setting for
            `git_push`/`open_pull_request`, so this flag is the only way
            to let an unattended run push or open a PR.
        plan: If set, a read-only planning call runs first — only
            `read_file`/`glob_files`/`search_text` available to it (see
            `~agentmeshai.tools.register_read_only_tools`) — proposing a
            plan that `plan_approve_fn` must approve before the execution
            loop above runs at all. On rejection or an unparseable plan,
            this returns immediately with `status` `"PLAN_REJECTED"` or
            `"FAILED"` and nothing executes. On approval, the approved
            plan is folded into `task_description` as extra context (see
            `_goal_with_plan`) — the execution agent still makes its own
            tactical tool-call decisions, this isn't a rigid script.
        plan_approve_fn: Required when `plan` is set — called once with
            the proposed `PendingPlan`; return `True` to proceed to
            execution, `False` to stop here. Raises `ValueError`
            immediately (before any model call) if `plan` is set and
            this is omitted — the same preflight shape
            `fix_mode.run_fix`'s `open_pr`/`pr_approve_fn` already has.

    Returns:
        A summary of what happened, regardless of whether the task
        actually finished — a budget ceiling being hit is reported here,
        never raised or silently treated as success.

    Raises:
        ValueError: If `plan` is set but `plan_approve_fn` is omitted —
            checked before any model call, so no cost is spent on a run
            that could never get past the approval step.
    """
    if plan and plan_approve_fn is None:
        raise ValueError("plan=True requires plan_approve_fn.")

    plan_input_tokens = 0
    plan_output_tokens = 0
    plan_cost_usd = 0.0
    pending_plan: Optional[PendingPlan] = None

    if plan:
        plan_registry = ToolRegistry()
        register_read_only_tools(plan_registry, project_root)
        plan_config = AgentConfig(
            name="task-mode-plan",
            model=model or DEFAULT_MODEL,
            system_prompt=build_system_prompt(_PLANNING_SYSTEM_PROMPT, project_root),
            max_steps=DEFAULT_PLAN_MAX_STEPS,
            max_cost_usd=DEFAULT_PLAN_MAX_COST_USD,
            max_wall_clock_seconds=DEFAULT_PLAN_MAX_WALL_CLOCK_SECONDS,
            requires_approval_for=[],
            model_override=model if (router is not None and model is not None) else None,
        )
        plan_agent = Agent(
            plan_config,
            plan_registry,
            client=client,
            event_log_path=event_log_path,
            context_optimizer=context_optimizer,
            router=router,
        )
        plan_state = plan_agent.run(
            task_description, run_id=f"{run_id}-plan" if run_id else None
        )
        plan_summary = _summarize(plan_state)
        plan_input_tokens = plan_summary.total_input_tokens
        plan_output_tokens = plan_summary.total_output_tokens
        plan_cost_usd = plan_summary.total_cost_usd

        if plan_state.status is not RunStatus.COMPLETE:
            # The planning call itself didn't finish -- nothing to show
            # a human, so nothing to approve. Reported exactly like any
            # other budget/failure outcome, just labeled as happening
            # during planning rather than execution.
            prefix = "Planning phase did not complete"
            return replace(
                plan_summary,
                final_answer=(
                    f"{prefix}: {plan_summary.final_answer}"
                    if plan_summary.final_answer
                    else f"{prefix}."
                ),
            )

        parsed = _extract_plan_json(plan_state.final_answer)
        if parsed is None:
            return replace(
                plan_summary,
                status=RunStatus.FAILED.value,
                final_answer="Could not parse a plan from the model's response.",
            )

        pending_plan = PendingPlan(
            goal=task_description,
            summary=str(parsed.get("summary", "")),
            steps=[str(step) for step in parsed.get("steps", [])],
        )
        if not plan_approve_fn(pending_plan):
            return replace(
                plan_summary,
                status="PLAN_REJECTED",
                final_answer="Plan rejected; no changes were made.",
                plan=pending_plan,
            )

        task_description = _goal_with_plan(task_description, pending_plan)

    registry = ToolRegistry()
    _, _, _, _, _, git = register_default_tools(
        registry, project_root, confine_command_paths=confine_command_paths
    )
    if mcp_toolset is not None:
        mcp_toolset.register(registry)

    config = AgentConfig(
        name="task-mode",
        model=model or DEFAULT_MODEL,
        system_prompt=build_system_prompt(SYSTEM_PROMPT, project_root),
        max_steps=max_steps,
        max_cost_usd=max_cost_usd,
        max_wall_clock_seconds=max_wall_clock_seconds,
        requires_approval_for=(
            (mcp_toolset.gated_tool_names if mcp_toolset is not None else [])
            + (git.gated_tool_names if git is not None else [])
        ),
        model_override=model if (router is not None and model is not None) else None,
    )
    agent = Agent(
        config,
        registry,
        client=client,
        event_log_path=event_log_path,
        context_optimizer=context_optimizer,
        router=router,
    )

    state = agent.run(task_description, run_id=run_id)
    while state.status is RunStatus.WAITING_APPROVAL:
        # No human is watching an unattended `agent do` run to resolve
        # this the way fix/chat mode's real prompts do, so it's resolved
        # right here, by policy, rather than left hanging indefinitely.
        state = agent.resume(
            state,
            approved=auto_approve_gated_calls,
            resolver_note=(
                "auto-approved: auto_approve_gated_calls=True for this task-mode run"
                if auto_approve_gated_calls
                else "denied: task mode has no interactive approval loop; "
                "pass auto_approve_gated_calls=True (--yes) to approve, or "
                "mark the MCP server trusted to never gate it"
            ),
        )
    summary = _summarize(state)
    if pending_plan is not None:
        summary = replace(
            summary,
            total_input_tokens=summary.total_input_tokens + plan_input_tokens,
            total_output_tokens=summary.total_output_tokens + plan_output_tokens,
            total_cost_usd=summary.total_cost_usd + plan_cost_usd,
            plan=pending_plan,
        )
    return summary


def _summarize(state: RunState) -> TaskSummary:
    """Turn a run's recorded events into a :class:`TaskSummary`."""
    returncodes: dict[Optional[str], Any] = {}
    for event in state.events:
        if (
            event.type is EventType.TOOL_RESULT
            and event.payload.get("tool_name") == "run_command"
        ):
            result = (event.payload.get("response") or {}).get("result")
            returncodes[event.payload.get("tool_use_id")] = (
                result.get("returncode") if isinstance(result, dict) else None
            )

    files_changed: list[str] = []
    seen_files: set[str] = set()
    commands_run: list[dict[str, Any]] = []
    total_input_tokens = 0
    total_output_tokens = 0

    for event in state.events:
        if event.type is EventType.TOOL_CALL:
            tool_name = event.payload.get("tool_name")
            params = event.payload.get("params") or {}
            if tool_name in ("write_file", "apply_patch"):
                path = params.get("path")
                if path and path not in seen_files:
                    seen_files.add(path)
                    files_changed.append(path)
            elif tool_name == "run_command":
                tool_use_id = event.payload.get("tool_use_id")
                commands_run.append(
                    {
                        "cmd": params.get("cmd"),
                        "returncode": returncodes.get(tool_use_id),
                    }
                )
        elif (
            event.type is EventType.LLM_CALL
            and event.payload.get("phase") == "response"
        ):
            total_input_tokens += event.payload.get("input_tokens", 0)
            total_output_tokens += event.payload.get("output_tokens", 0)

    return TaskSummary(
        status=state.status.value,
        final_answer=state.final_answer,
        files_changed=files_changed,
        commands_run=commands_run,
        total_input_tokens=total_input_tokens,
        total_output_tokens=total_output_tokens,
        total_cost_usd=state.total_cost_usd,
        budget_exceeded=state.status is RunStatus.BUDGET_EXCEEDED,
    )


def _extract_plan_json(text: Optional[str]) -> Optional[dict[str, Any]]:
    """Parse the planning call's response as ``{"summary": ..., "steps": [...]}}``.

    Mirrors ``scan_mode._extract_json_object`` exactly (strip a markdown
    code fence if present, then ``json.loads``, never raise) plus one
    extra check: ``"steps"`` must actually be a list, or this is just as
    unusable a "plan" as malformed JSON would be. ``None`` means
    "couldn't be parsed as a usable plan" — never an exception for a
    caller to catch.
    """
    if text is None:
        return None
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = stripped.strip("`")
        newline = stripped.find("\n")
        if newline != -1 and not stripped[:newline].strip().startswith(("[", "{")):
            stripped = stripped[newline + 1 :]
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, dict) or not isinstance(parsed.get("steps"), list):
        return None
    return parsed


def _goal_with_plan(task_description: str, pending: PendingPlan) -> str:
    """The execution agent's goal, enriched with the plan a human already
    approved — extra context, not a rigid script: the execution agent
    still makes its own tactical tool-call decisions turn by turn, and
    can deviate from the plan if it explains why in its final answer."""
    steps = "\n".join(f"{i + 1}. {step}" for i, step in enumerate(pending.steps))
    return (
        f"{task_description}\n\n"
        f"A plan for this task was already proposed and approved by a "
        f"human:\n{pending.summary}\n{steps}\n\n"
        f"Follow this plan. If partway through you discover it needs to "
        f"change, explain why in your final answer rather than silently "
        f"deviating without comment."
    )
