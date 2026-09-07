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
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Union

from .agent import Agent
from .context_compression import ContextOptimizer
from .mcp_integration import MCPToolset
from .memory import build_system_prompt
from .models import AgentConfig, EventType, RunState, RunStatus
from .registry import ToolRegistry
from .router import ModelRouter
from .tools import register_default_tools

__all__ = ["TaskSummary", "run_task"]

#: Model used when neither `model` nor a router's own default applies.
DEFAULT_MODEL = "claude-sonnet-5"

#: The "sane default per-task budget" the build sequence asks for.
#: Override any of these per call, or per CLI invocation via a flag.
DEFAULT_MAX_COST_USD = 2.0
DEFAULT_MAX_STEPS = 30
DEFAULT_MAX_WALL_CLOCK_SECONDS = 600.0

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


@dataclass
class TaskSummary:
    """What one task-mode run produced.

    Attributes:
        status: The run's final :class:`~agentmeshai.models.RunStatus`
            value (``"COMPLETE"``, ``"BUDGET_EXCEEDED"``, ``"FAILED"``,
            or ``"WAITING_APPROVAL"``).
        final_answer: The agent's own closing summary, when it completed.
        files_changed: Distinct paths touched via ``write_file`` or
            ``apply_patch``, in the order first touched.
        commands_run: Every ``run_command`` call issued, in order, as
            ``{"cmd": ..., "returncode": ...}``. ``returncode`` is
            ``None`` if the result couldn't be read back (e.g. the tool
            call itself failed before producing one).
        total_input_tokens: Summed across every model call this run made.
        total_output_tokens: Summed across every model call this run made.
        total_cost_usd: This run's own running total, from whichever
            model(s)/provider(s) actually handled it — an estimate, not a
            billed amount (see ``docs/event-log.md``'s own caveat on this).
        budget_exceeded: Whether the run stopped for hitting a budget
            ceiling rather than finishing on its own. When true, this is
            reported, never hidden — the task did not silently continue
            past its limit.
    """

    status: str
    final_answer: Optional[str]
    files_changed: list[str]
    commands_run: list[dict[str, Any]]
    total_input_tokens: int
    total_output_tokens: int
    total_cost_usd: float
    budget_exceeded: bool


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

    Returns:
        A summary of what happened, regardless of whether the task
        actually finished — a budget ceiling being hit is reported here,
        never raised or silently treated as success.
    """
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
    return _summarize(state)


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
