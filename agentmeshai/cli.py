"""Command-line entry point: the ``compy`` console script.

Thin argument-parsing and formatting layer over
:func:`agentmeshai.task_mode.run_task` (``compy do``),
:func:`agentmeshai.scan_mode.run_scan` (``compy scan``),
:func:`agentmeshai.fix_mode.run_fix` (``compy fix``), and
:class:`agentmeshai.chat_mode.ChatSession` (``compy chat``) — nothing
here decides how a task gets done, a scan gets run, a fix gets approved,
or a chat turn gets resolved; it only turns CLI flags into those
functions' arguments and their summary dataclasses/state back into
readable output.
"""

from __future__ import annotations

import argparse
import json
import queue
import shlex
import sys
import threading
from dataclasses import replace
from pathlib import Path
from typing import Callable, Optional, Sequence, Union

from .chat_mode import (
    DEFAULT_MAX_COST_USD as CHAT_DEFAULT_MAX_COST_USD,
    DEFAULT_MAX_STEPS as CHAT_DEFAULT_MAX_STEPS,
    DEFAULT_MAX_WALL_CLOCK_SECONDS as CHAT_DEFAULT_MAX_WALL_CLOCK_SECONDS,
    DEFAULT_SESSION_MAX_COST_USD as CHAT_DEFAULT_SESSION_MAX_COST_USD,
    DEFAULT_SESSION_MAX_TURNS as CHAT_DEFAULT_SESSION_MAX_TURNS,
    DEFAULT_SESSION_MAX_WALL_CLOCK_SECONDS as CHAT_DEFAULT_SESSION_MAX_WALL_CLOCK_SECONDS,
    ChatSession,
    ChatSessionSummary,
    PendingChatApproval,
)
from .context_compression import ContextOptimizer
from .fix_mode import (
    DEFAULT_MAX_COST_USD as FIX_DEFAULT_MAX_COST_USD,
    DEFAULT_MAX_STEPS as FIX_DEFAULT_MAX_STEPS,
    DEFAULT_MAX_WALL_CLOCK_SECONDS as FIX_DEFAULT_MAX_WALL_CLOCK_SECONDS,
    Finding,
    FixSummary,
    PendingPatch,
    PendingPullRequest,
    fix_finding,
    load_findings,
    run_fix,
)
from .mcp_integration import MCPSettings, MCPToolset
from .memory import MEMORY_FILENAME, append_memory_note
from .models import RunStatus
from .router import ModelRouter, RouterSettings
from .scan_mode import (
    DEFAULT_MAX_COST_USD as SCAN_DEFAULT_MAX_COST_USD,
    DEFAULT_MAX_FILES,
    DEFAULT_PATTERN,
    ScanSummary,
    findings_to_json,
    merge_findings,
    run_scan,
    verify_finding,
)
from .task_mode import (
    DEFAULT_MAX_COST_USD,
    DEFAULT_MAX_STEPS,
    DEFAULT_MAX_WALL_CLOCK_SECONDS,
    PendingPlan,
    TaskSummary,
    run_task,
)

__all__ = [
    "build_parser",
    "format_chat_summary",
    "format_fix_summary",
    "format_scan_summary",
    "format_summary",
    "main",
]


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level ``compy`` CLI parser."""
    parser = argparse.ArgumentParser(
        prog="compy", description="A coding agent built on agentmeshai."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    _add_do_subcommand(subparsers)
    _add_scan_subcommand(subparsers)
    _add_fix_subcommand(subparsers)
    _add_chat_subcommand(subparsers)
    _add_remember_subcommand(subparsers)
    return parser


def _add_command_confinement_arg(parser: argparse.ArgumentParser) -> None:
    """`--confine-command-paths`: shared by every mode that registers
    run_command (do/fix/chat — scan mode's read-only nodes never do)."""
    parser.add_argument(
        "--confine-command-paths",
        action="store_true",
        help="Refuse a run_command call whose arguments (including the "
        "command name itself) resolve outside --project-root. Off by "
        "default: it's a heuristic over shell-word-split tokens, not "
        "real filesystem mediation, and can reject a legitimate absolute "
        "path along with a malicious one. See docs/tools.md.",
    )


def _add_mcp_config_arg(parser: argparse.ArgumentParser) -> None:
    """`--mcp-config`: shared by every mode MCP is wired into (do/fix/chat
    — scan mode's read-only nodes never get it, by design)."""
    parser.add_argument(
        "--mcp-config",
        default=None,
        metavar="PATH",
        help="Path to an MCP settings JSON file (see mcp_settings.example.json) "
        "connecting one or more MCP servers' tools in. Every tool from a "
        "server not marked \"trusted\" is approval-gated. Requires the "
        "optional `mcp` package (`pip install agentmeshai[mcp]`). See "
        "docs/mcp.md.",
    )


def _add_router_and_optimizer_args(parser: argparse.ArgumentParser) -> None:
    """Flags shared by every mode: routing, compression, recording."""
    parser.add_argument(
        "--model",
        default=None,
        help="Model to use. With --router-settings, forces this model "
        "instead of the router's own default; without it, sets the "
        "model directly (default: claude-sonnet-5).",
    )
    parser.add_argument(
        "--router-settings",
        default=None,
        metavar="PATH",
        help="Path to a router settings JSON file (see "
        "router_settings.example.json) to enable multi-provider routing. "
        "Omit to talk directly to Anthropic.",
    )
    parser.add_argument(
        "--optimize",
        dest="optimize",
        action="store_true",
        default=True,
        help="Compress oversized tool output before it reaches the model "
        "(default: on).",
    )
    parser.add_argument(
        "--no-optimize",
        dest="optimize",
        action="store_false",
        help="Disable context compression.",
    )
    parser.add_argument(
        "--event-log",
        default=None,
        metavar="PATH",
        help="JSONL file to record this run to, for later replay.",
    )
    parser.add_argument(
        "--metrics",
        default=None,
        metavar="PATH",
        help="JSONL file for per-tool-call compression and per-model-call "
        "routing metrics. Shared between the optimizer and the router "
        "when both are enabled.",
    )


def _router_from_args(args: argparse.Namespace) -> Optional[ModelRouter]:
    if not args.router_settings:
        return None
    settings = RouterSettings.from_file(args.router_settings)
    return ModelRouter(settings, metrics_path=args.metrics)


def _optimizer_from_args(args: argparse.Namespace) -> Optional[ContextOptimizer]:
    return ContextOptimizer(metrics_path=args.metrics) if args.optimize else None


def _mcp_toolset_from_args(args: argparse.Namespace) -> Optional[MCPToolset]:
    """Build and connect an `MCPToolset` from `--mcp-config`, or `None`.

    Connects eagerly, here, so a misconfigured or unreachable server is
    reported before anything else about the run starts — never silently
    offering fewer tools than configured. The caller owns the returned
    toolset's lifecycle and must call `.close()` once done with it
    (`_run_chat` does this in a `finally`).
    """
    mcp_config = getattr(args, "mcp_config", None)
    if not mcp_config:
        return None
    settings = MCPSettings.from_file(mcp_config)
    toolset = MCPToolset(settings)
    toolset.connect()
    return toolset


# ---------------------------------------------------------------------------
# `compy do`
# ---------------------------------------------------------------------------


def _add_do_subcommand(subparsers: "argparse._SubParsersAction") -> None:
    parser = subparsers.add_parser(
        "do", help="Run a single coding task end to end."
    )
    parser.add_argument("task", help="What to do, in natural language.")
    parser.add_argument(
        "--project-root",
        default=".",
        help="Directory to sandbox file-editing and shell tools to. "
        "Default: the current directory.",
    )
    parser.add_argument(
        "--max-cost",
        type=float,
        default=None,
        metavar="USD",
        help=f"USD budget ceiling for this task (default: {DEFAULT_MAX_COST_USD}).",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help=f"Reasoning/tool-call step ceiling (default: {DEFAULT_MAX_STEPS}).",
    )
    parser.add_argument(
        "--max-wall-clock",
        type=float,
        default=None,
        metavar="SECONDS",
        help="Wall-clock time ceiling, in seconds "
        f"(default: {DEFAULT_MAX_WALL_CLOCK_SECONDS}).",
    )
    _add_mcp_config_arg(parser)
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Auto-approve every gated call this run makes -- an "
        "untrusted MCP server's tool (see --mcp-config), git_push/"
        "open_pull_request if this project is a git repository, or (with "
        "--plan) the proposed plan itself. The only things task mode "
        "ever gates, since it runs unattended. Off by default: with no "
        "human to ask, a gated call is denied and the model is told why, "
        "rather than left unresolved.",
    )
    parser.add_argument(
        "--plan",
        action="store_true",
        help="Propose a plan first (a read-only exploration call), show "
        "it, and only run the task if it's approved -- see --yes to "
        "approve without prompting, for unattended use. Off by default: "
        "task mode plans and executes in one continuous loop, as before.",
    )
    _add_command_confinement_arg(parser)
    _add_router_and_optimizer_args(parser)


def format_summary(summary: TaskSummary) -> str:
    """Render a :class:`~agentmeshai.task_mode.TaskSummary` for humans."""
    lines = [f"Status: {summary.status}"]
    if summary.budget_exceeded:
        lines.append(
            "Budget limit reached before the task finished — stopped "
            "here rather than continuing past it."
        )
    if summary.plan is not None:
        lines.append("")
        lines.append(f"Plan: {summary.plan.summary}")
        lines.extend(f"  {i + 1}. {step}" for i, step in enumerate(summary.plan.steps))
    if summary.final_answer:
        lines.append("")
        lines.append(summary.final_answer)

    lines.append("")
    lines.append(f"Files changed ({len(summary.files_changed)}):")
    if summary.files_changed:
        lines.extend(f"  - {path}" for path in summary.files_changed)
    else:
        lines.append("  (none)")

    lines.append("")
    lines.append(f"Commands run ({len(summary.commands_run)}):")
    if summary.commands_run:
        for entry in summary.commands_run:
            returncode = entry["returncode"]
            status = "ok" if returncode == 0 else f"exit {returncode}"
            lines.append(f"  - {entry['cmd']}  [{status}]")
    else:
        lines.append("  (none)")

    lines.append("")
    total_tokens = summary.total_input_tokens + summary.total_output_tokens
    lines.append(
        f"Tokens used: {summary.total_input_tokens} in / "
        f"{summary.total_output_tokens} out / {total_tokens} total"
    )
    lines.append(f"Estimated cost: ${summary.total_cost_usd:.4f}")
    return "\n".join(lines)


def _interactive_approve_plan(
    pending: PendingPlan, *, read_line: Callable[[str], str] = input
) -> bool:
    """The real approval gate for `--plan`'s one run-level confirmation
    — a decision about whether a second agent run should even start, the
    same shape `--open-pr`'s `_interactive_approve_pr` already has."""
    print(f"\n--- Proposed plan for: {pending.goal} ---")
    print(pending.summary)
    for i, step in enumerate(pending.steps):
        print(f"  {i + 1}. {step}")
    answer = read_line("Proceed with this plan? [y/N]: ").strip().lower()
    return answer in ("y", "yes")


def _run_do(args: argparse.Namespace) -> int:
    budget_kwargs = {}
    if args.max_cost is not None:
        budget_kwargs["max_cost_usd"] = args.max_cost
    if args.max_steps is not None:
        budget_kwargs["max_steps"] = args.max_steps
    if args.max_wall_clock is not None:
        budget_kwargs["max_wall_clock_seconds"] = args.max_wall_clock

    mcp_toolset = _mcp_toolset_from_args(args)
    try:
        summary = run_task(
            args.task,
            args.project_root,
            router=_router_from_args(args),
            context_optimizer=_optimizer_from_args(args),
            model=args.model,
            event_log_path=args.event_log,
            confine_command_paths=args.confine_command_paths,
            mcp_toolset=mcp_toolset,
            auto_approve_gated_calls=args.yes,
            plan=args.plan,
            plan_approve_fn=(
                (lambda pending: True if args.yes else _interactive_approve_plan(pending))
                if args.plan
                else None
            ),
            **budget_kwargs,
        )
        print(format_summary(summary))
        return 0 if summary.status == "COMPLETE" else 1
    finally:
        if mcp_toolset is not None:
            mcp_toolset.close()


# ---------------------------------------------------------------------------
# `compy scan`
# ---------------------------------------------------------------------------


def _add_scan_subcommand(subparsers: "argparse._SubParsersAction") -> None:
    parser = subparsers.add_parser(
        "scan", help="Review a codebase for bugs, security issues, and code smells."
    )
    parser.add_argument(
        "path", nargs="?", default=".", help="Directory to scan. Default: '.'."
    )
    parser.add_argument(
        "--pattern",
        default=DEFAULT_PATTERN,
        help=f"Glob pattern selecting files to scan (default: {DEFAULT_PATTERN!r}).",
    )
    parser.add_argument(
        "--max-files",
        type=int,
        default=None,
        help=f"Cap on how many files to scan (default: {DEFAULT_MAX_FILES}).",
    )
    parser.add_argument(
        "--max-cost",
        type=float,
        default=None,
        metavar="USD",
        help="USD budget ceiling for the whole scan (default: "
        f"{SCAN_DEFAULT_MAX_COST_USD}).",
    )
    parser.add_argument(
        "--findings-json",
        default="findings.json",
        metavar="PATH",
        help="Where to write the machine-readable findings list "
        "(default: findings.json).",
    )
    _add_router_and_optimizer_args(parser)


def format_scan_summary(summary: ScanSummary) -> str:
    """Render a :class:`~agentmeshai.scan_mode.ScanSummary` for humans."""
    lines = []

    # Compression stats first and prominent — scan is the highest-token-
    # volume mode, per the build sequence's own instruction.
    if summary.tokens_before_compression or summary.tokens_after_compression:
        before = summary.tokens_before_compression
        after = summary.tokens_after_compression
        reduction = (1 - after / before) * 100 if before else 0.0
        lines.append("=== Context compression ===")
        lines.append(f"Tokens before compression: {before}")
        lines.append(f"Tokens after compression:  {after}")
        lines.append(f"Reduction: {reduction:.1f}%")
        lines.append("")

    lines.append(f"Status: {summary.status}")
    if summary.status == "BUDGET_EXCEEDED":
        lines.append(
            "Budget limit reached before the scan finished — stopped "
            "here rather than continuing past it."
        )
    lines.append(f"Scanned {len(summary.files_scanned)} file(s).")
    if summary.parse_errors:
        lines.append(
            f"Warning: {len(summary.parse_errors)} node(s) did not return "
            f"parseable JSON and were skipped: {', '.join(summary.parse_errors)}."
        )

    by_severity: dict[str, int] = {}
    for finding in summary.findings:
        by_severity[finding.severity] = by_severity.get(finding.severity, 0) + 1
    if summary.findings:
        breakdown = ", ".join(
            f"{count} {severity}"
            for severity, count in sorted(by_severity.items())
        )
        lines.append(f"Found {len(summary.findings)} issue(s): {breakdown}.")
    else:
        lines.append("Found 0 issues.")

    if summary.report_text:
        lines.append("")
        lines.append(summary.report_text)

    lines.append("")
    total_tokens = summary.total_input_tokens + summary.total_output_tokens
    lines.append(
        f"Tokens used: {summary.total_input_tokens} in / "
        f"{summary.total_output_tokens} out / {total_tokens} total"
    )
    lines.append(f"Estimated cost: ${summary.total_cost_usd:.4f}")
    return "\n".join(lines)


def _load_existing_findings(findings_json: str) -> list[Finding]:
    """The report a previous scan wrote, or ``[]`` if there isn't one yet
    (a first run) or it can't be read (corrupt/foreign JSON) — never
    raises, since a merge target that can't be read is the same as no
    merge target at all."""
    path = Path(findings_json)
    if not path.exists():
        return []
    try:
        return load_findings(path)
    except (OSError, json.JSONDecodeError, TypeError):
        return []


def _run_scan(args: argparse.Namespace) -> int:
    kwargs = {}
    if args.max_files is not None:
        kwargs["max_files"] = args.max_files
    if args.max_cost is not None:
        kwargs["max_cost_usd"] = args.max_cost

    summary = run_scan(
        args.path,
        pattern=args.pattern,
        router=_router_from_args(args),
        context_optimizer=_optimizer_from_args(args),
        model=args.model,
        event_log_path=args.event_log,
        **kwargs,
    )

    # A second scan against the same report merges rather than overwrites:
    # an already-fixed finding stays fixed even if this run's model didn't
    # happen to redetect it, and a still-open one keeps its id rather than
    # every finding reshuffling just because the array order changed. See
    # `merge_findings`.
    existing = _load_existing_findings(args.findings_json)
    merged = merge_findings(existing, summary.findings) if existing else summary.findings

    with open(args.findings_json, "w", encoding="utf-8") as handle:
        handle.write(findings_to_json(merged))

    print(format_scan_summary(summary))
    print(f"\nWrote {len(merged)} finding(s) to {args.findings_json}")
    return 0 if summary.status == "COMPLETE" else 1


# ---------------------------------------------------------------------------
# `compy fix`
# ---------------------------------------------------------------------------


def _add_fix_subcommand(subparsers: "argparse._SubParsersAction") -> None:
    parser = subparsers.add_parser(
        "fix",
        help="Propose and, on approval, apply a fix for one or more scan findings.",
    )
    parser.add_argument(
        "finding_id",
        nargs="?",
        default=None,
        help="Fix this one finding by id (from findings.json). Omit when using --all.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Fix every matching finding instead of just one.",
    )
    parser.add_argument(
        "--file",
        default=None,
        metavar="PATH",
        help="With --all, restrict to findings in this one file.",
    )
    parser.add_argument(
        "--findings-json",
        default="findings.json",
        metavar="PATH",
        help="Findings file produced by `compy scan` (default: findings.json).",
    )
    parser.add_argument(
        "--project-root",
        default=".",
        help="Directory to sandbox file-editing and shell tools to. "
        "Default: the current directory.",
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Auto-approve every proposed patch without prompting. Use "
        "with care — this defeats the point of the approval gate.",
    )
    parser.add_argument(
        "--open-pr",
        action="store_true",
        help="Instead of leaving fixes in the working tree, commit every "
        "fix from this run onto one new branch and open one pull request "
        "for all of them — after a separate confirmation prompt, once "
        "every finding is done. Requires a git repository with a "
        "GitHub-style origin remote, the `gh` CLI, and a clean working "
        "tree before starting.",
    )
    parser.add_argument(
        "--max-cost",
        type=float,
        default=None,
        metavar="USD",
        help=f"USD budget ceiling per finding (default: {FIX_DEFAULT_MAX_COST_USD}).",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help=f"Reasoning/tool-call step ceiling per finding (default: {FIX_DEFAULT_MAX_STEPS}).",
    )
    parser.add_argument(
        "--max-wall-clock",
        type=float,
        default=None,
        metavar="SECONDS",
        help="Wall-clock time ceiling per finding, in seconds "
        f"(default: {FIX_DEFAULT_MAX_WALL_CLOCK_SECONDS}).",
    )
    _add_mcp_config_arg(parser)
    _add_command_confinement_arg(parser)
    _add_router_and_optimizer_args(parser)


def _interactive_approve(
    finding: Finding, pending: PendingPatch, *, read_line: Callable[[str], str] = input
) -> bool:
    """The real approval gate: show what's pending and its reasoning, ask on stdin.

    `apply_patch` keeps its own diff-focused rendering; any other gated
    tool — most commonly an untrusted MCP server's, if one is checked
    before the patch is proposed — gets a generic one showing its name
    and raw arguments instead, since there's no diff to show.

    Args:
        finding, pending: What to show and decide on.
        read_line: How to prompt and read the answer — the builtin
            `input` by default. `/scan-fix` (inside `compy chat`)
            supplies a queue-backed substitute instead, since a
            background thread already owns stdin there — see
            `_run_chat`'s own docstring.
    """
    if pending.tool_name == "apply_patch":
        print(f"\n--- Proposed patch for finding {finding.id} ({finding.severity}) ---")
        print(f"Finding: {finding.description}")
        print(f"File: {pending.path}")
        if pending.reasoning:
            print(f"Reasoning: {pending.reasoning}")
        print("Diff:")
        print(pending.diff)
        prompt = "Approve this patch? [y/N]: "
    else:
        print(f"\n--- Pending tool call for finding {finding.id} ({finding.severity}) ---")
        print(f"Finding: {finding.description}")
        print(f"Tool: {pending.tool_name}")
        if pending.reasoning:
            print(f"Reasoning: {pending.reasoning}")
        print("Arguments:")
        print(json.dumps(pending.params, indent=2, default=str))
        prompt = "Approve this tool call? [y/N]: "
    answer = read_line(prompt).strip().lower()
    return answer in ("y", "yes")


def _interactive_approve_pr(
    pending: PendingPullRequest, *, read_line: Callable[[str], str] = input
) -> bool:
    """The real approval gate for `--open-pr`'s one run-level confirmation.

    A separate decision from each finding's own `apply_patch` approval:
    that one only ever confirmed a local file edit, this one confirms
    pushing to a remote and opening a pull request.
    """
    print(f"\n--- About to open a pull request ({len(pending.findings)} fix(es)) ---")
    print(f"Branch: {pending.branch} (from {pending.base_branch})")
    print(f"Files: {', '.join(pending.files)}")
    print(f"Title: {pending.title}")
    print("Body:")
    print(pending.body)
    answer = read_line("Commit, push, and open this pull request? [y/N]: ").strip().lower()
    return answer in ("y", "yes")


def format_fix_summary(summary: FixSummary) -> str:
    """Render a :class:`~agentmeshai.fix_mode.FixSummary` for humans."""
    lines = [
        f"Fixed: {len(summary.fixed)}, Skipped: {len(summary.skipped)}, "
        f"Failed: {len(summary.failed)}",
        "",
    ]
    for result in summary.results:
        lines.append(f"[{result.outcome.upper()}] {result.finding_id}: {result.detail}")
    pr = summary.pull_request
    if pr is not None:
        lines.append("")
        if pr.error:
            lines.append(f"Pull request: {pr.error}")
        elif pr.pr_url:
            lines.append(f"Pull request: {pr.pr_url}")
        elif pr.approved is False:
            lines.append(
                f"Pull request: not opened (you said no) — fixes are on "
                f"branch {pr.branch!r}, uncommitted."
            )
        elif pr.approved is None:
            lines.append("Pull request: none — nothing was fixed in this run.")
    return "\n".join(lines)


def _select_findings(args: argparse.Namespace) -> Optional[list[Finding]]:
    """Return the findings this invocation targets, or None on a usage error."""
    findings = load_findings(args.findings_json)
    if args.all:
        if args.file is None:
            return findings
        return [f for f in findings if f.file == args.file]
    if args.finding_id:
        selected = [f for f in findings if f.id == args.finding_id]
        if not selected:
            print(
                f"No finding with id {args.finding_id!r} in {args.findings_json}",
                file=sys.stderr,
            )
            return None
        return selected
    print(
        "Specify a finding id, or --all (optionally with --file).",
        file=sys.stderr,
    )
    return None


def _run_fix(args: argparse.Namespace) -> int:
    findings = _select_findings(args)
    if findings is None:
        return 2
    if not findings:
        print("No matching findings.")
        return 0

    budget_kwargs = {}
    if args.max_cost is not None:
        budget_kwargs["max_cost_usd"] = args.max_cost
    if args.max_steps is not None:
        budget_kwargs["max_steps"] = args.max_steps
    if args.max_wall_clock is not None:
        budget_kwargs["max_wall_clock_seconds"] = args.max_wall_clock

    def _fix_approve_fn(finding: Finding, pending: PendingPatch) -> bool:
        # --yes only ever concerns apply_patch, its original single
        # purpose; an untrusted MCP server's tool is a different trust
        # decision and always goes through the real prompt regardless,
        # exactly like chat mode's --auto-approve.
        if args.yes and pending.tool_name == "apply_patch":
            return True
        return _interactive_approve(finding, pending)

    mcp_toolset = _mcp_toolset_from_args(args)
    try:
        summary = run_fix(
            findings,
            args.project_root,
            approve_fn=_fix_approve_fn,
            router=_router_from_args(args),
            context_optimizer=_optimizer_from_args(args),
            model=args.model,
            event_log_path=args.event_log,
            confine_command_paths=args.confine_command_paths,
            mcp_toolset=mcp_toolset,
            open_pr=args.open_pr,
            pr_approve_fn=_interactive_approve_pr if args.open_pr else None,
            **budget_kwargs,
        )
    except ValueError as exc:
        print(f"--open-pr: {exc}", file=sys.stderr)
        return 2
    finally:
        if mcp_toolset is not None:
            mcp_toolset.close()

    print(format_fix_summary(summary))
    pr_ok = summary.pull_request is None or not summary.pull_request.error
    return 0 if not summary.failed and pr_ok else 1


# ---------------------------------------------------------------------------
# `compy chat`
# ---------------------------------------------------------------------------


def _add_chat_subcommand(subparsers: "argparse._SubParsersAction") -> None:
    parser = subparsers.add_parser(
        "chat",
        help="Start an interactive, persistent coding chat session "
        "(the default when compy is run with no subcommand).",
    )
    parser.add_argument(
        "--project-root",
        default=".",
        help="Directory to sandbox file-editing and shell tools to. "
        "Default: the current directory.",
    )
    parser.add_argument(
        "--auto-approve",
        action="store_true",
        help="Skip the approval prompt for apply_patch for this whole "
        "session (task-mode-style autonomy). Off by default — a real "
        "prompt before every patch.",
    )
    parser.add_argument(
        "--stream",
        dest="stream",
        action="store_true",
        default=True,
        help="Print the assistant's answer as it arrives, token by token "
        "(default: on). Only takes effect without --router-settings — "
        "the router's adapters have no streaming counterpart, so a "
        "routed session always prints the full answer at once regardless "
        "of this flag.",
    )
    parser.add_argument(
        "--no-stream",
        dest="stream",
        action="store_false",
        help="Print each turn's full answer at once, instead of "
        "streaming it.",
    )
    parser.add_argument(
        "--max-cost",
        type=float,
        default=None,
        metavar="USD",
        help=f"USD budget ceiling per turn (default: {CHAT_DEFAULT_MAX_COST_USD}).",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help=f"Reasoning/tool-call step ceiling per turn (default: {CHAT_DEFAULT_MAX_STEPS}).",
    )
    parser.add_argument(
        "--max-wall-clock",
        type=float,
        default=None,
        metavar="SECONDS",
        help="Wall-clock time ceiling per turn, in seconds "
        f"(default: {CHAT_DEFAULT_MAX_WALL_CLOCK_SECONDS}).",
    )
    parser.add_argument(
        "--session-max-cost",
        type=float,
        default=None,
        metavar="USD",
        help="USD budget ceiling for the whole session, on top of the "
        f"per-turn one (default: {CHAT_DEFAULT_SESSION_MAX_COST_USD}; "
        "pass 0 or a negative value to disable).",
    )
    parser.add_argument(
        "--session-max-turns",
        type=int,
        default=None,
        help="Turn ceiling for the whole session "
        f"(default: {CHAT_DEFAULT_SESSION_MAX_TURNS}; pass 0 or a "
        "negative value to disable).",
    )
    parser.add_argument(
        "--session-max-wall-clock",
        type=float,
        default=None,
        metavar="SECONDS",
        help="Wall-clock time ceiling for the whole session, in seconds "
        f"(default: {CHAT_DEFAULT_SESSION_MAX_WALL_CLOCK_SECONDS}; pass "
        "0 or a negative value to disable).",
    )
    parser.add_argument(
        "--mcp-config",
        default=None,
        metavar="PATH",
        help="Path to an MCP settings JSON file (see mcp_settings.example.json) "
        "connecting one or more MCP servers' tools into this session. Every "
        "tool from a server not marked \"trusted\" is approval-gated, "
        "independent of --auto-approve. Requires the optional `mcp` package "
        "(`pip install agentmeshai[mcp]`).",
    )
    _add_command_confinement_arg(parser)
    _add_router_and_optimizer_args(parser)


def _add_remember_subcommand(subparsers: "argparse._SubParsersAction") -> None:
    parser = subparsers.add_parser(
        "remember",
        help=f"Append a note to {MEMORY_FILENAME}, read into every future "
        "compy do/fix/chat run in this project.",
    )
    parser.add_argument("note", help="What to remember.")
    parser.add_argument(
        "--project-root",
        default=".",
        help=f"Directory {MEMORY_FILENAME} lives in (created there if it "
        "doesn't exist yet). Default: the current directory.",
    )


def _run_remember(args: argparse.Namespace) -> int:
    try:
        path = append_memory_note(args.project_root, args.note)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(f"Remembered in {path}.")
    return 0


def _interactive_chat_approve(
    pending: PendingChatApproval, *, read_line: Callable[[str], str] = input
) -> bool:
    """The real approval gate: show what's pending and its reasoning, ask on stdin.

    `apply_patch` keeps its own diff-focused rendering (the shape this
    prompt originally had); any other gated tool — most commonly an
    untrusted MCP server's — gets a generic one showing its name and raw
    arguments instead, since there's no diff to show.

    Args:
        pending: What to show and decide on.
        read_line: How to prompt and read the answer — the builtin
            `input` by default; `_run_chat` supplies a queue-backed
            substitute instead, since a background thread there already
            owns stdin (see its own docstring for why).
    """
    if pending.tool_name == "apply_patch":
        print("\n--- Proposed patch ---")
        print(f"File: {pending.path}")
        if pending.reasoning:
            print(f"Reasoning: {pending.reasoning}")
        print("Diff:")
        print(pending.diff)
        prompt = "Approve this patch? [y/N]: "
    else:
        print("\n--- Proposed tool call ---")
        print(f"Tool: {pending.tool_name}")
        if pending.reasoning:
            print(f"Reasoning: {pending.reasoning}")
        print("Arguments:")
        print(json.dumps(pending.params, indent=2, default=str))
        prompt = "Approve this tool call? [y/N]: "
    answer = read_line(prompt).strip().lower()
    return answer in ("y", "yes")


def _format_running_totals(summary: ChatSessionSummary) -> str:
    total_tokens = summary.total_input_tokens + summary.total_output_tokens
    return (
        f"[tokens: {total_tokens} total ({summary.total_input_tokens} in / "
        f"{summary.total_output_tokens} out) | cost: ${summary.total_cost_usd:.4f}]"
    )


def format_chat_summary(summary: ChatSessionSummary) -> str:
    """Render a :class:`~agentmeshai.chat_mode.ChatSessionSummary` for humans."""
    lines = [
        "Session summary:",
        f"  Turns: {summary.turns}",
        f"  Files touched: {len(summary.files_touched)}",
    ]
    lines.extend(f"    - {path}" for path in summary.files_touched)
    total_tokens = summary.total_input_tokens + summary.total_output_tokens
    lines.append(
        f"  Tokens used: {summary.total_input_tokens} in / "
        f"{summary.total_output_tokens} out / {total_tokens} total"
    )
    lines.append(f"  Estimated cost: ${summary.total_cost_usd:.4f}")
    lines.append(f"  Duration: {summary.duration_seconds:.1f}s")
    if summary.session_budget_exceeded is not None:
        # Reported plainly, never silently: a session that stopped taking
        # turns because it hit a ceiling should say so in the same
        # summary a session that ended normally prints.
        lines.append(f"  Budget: EXCEEDED — {summary.session_budget_exceeded}")
    return "\n".join(lines)


def _none_if_disabled(value: Optional[float]) -> Optional[float]:
    """Treat a CLI-supplied ``0`` or negative ceiling as "disabled"."""
    return None if value is not None and value <= 0 else value


#: `/scan`'s report always lives here, regardless of which path was
#: scanned — "the root of the project" the user asked about, not
#: wherever a sub-path being scanned happens to be.
_CHAT_REPORT_FILENAME = "findings.json"


#: Pushed onto a chat session's stdin queue in place of a real line, when
#: the background reader hits EOF (Ctrl-D) or the fake `input` a test
#: supplies runs out (`StopIteration` — see `_start_stdin_reader`).
_STDIN_CLOSED = object()


def _start_stdin_reader() -> "queue.Queue":
    """Start the one background thread that ever reads a line of input
    for the rest of a `compy chat` session, and return the queue it feeds.

    Mid-run interruption needs a new line to be noticeable *while a turn
    is already running* — not just at the "you> " prompt between turns —
    which means something has to be reading stdin concurrently with
    `session.send(...)`. But stdin is one shared resource: two things
    both calling the real `input()` at once (the REPL's own prompt and,
    say, an approval prompt shown mid-turn) would race for the same line.
    So exactly one thread ever calls the real `input()` for the session's
    whole life, and everything else — `_run_chat`'s own prompt,
    `_interactive_chat_approve`, `_interactive_approve` when `/scan-fix`
    reuses it, and the turn loop's own `cancel_check` — reads from this
    queue instead (see `_queued_read_line`, `_make_cancel_check`).

    A daemon thread: a blocking read with nothing left to read it can't
    be joined cleanly on exit, so it's never explicitly stopped — it just
    stops mattering once the process (or, in a test, the function call)
    that reads its queue is done.
    """
    line_queue: "queue.Queue" = queue.Queue()

    def _reader() -> None:
        while True:
            try:
                line = input()
            except (EOFError, StopIteration):
                # StopIteration alongside EOFError: a test's fake `input`
                # (an exhausted `iter([...])`) raises this, not EOFError,
                # once it runs out — equally "nothing more will ever come."
                line_queue.put(_STDIN_CLOSED)
                return
            line_queue.put(line)

    threading.Thread(target=_reader, daemon=True).start()
    return line_queue


def _queued_read_line(line_queue: "queue.Queue") -> Callable[..., str]:
    """An `input`-compatible substitute that prints the prompt itself,
    then blocks on ``line_queue`` instead of calling the real `input()` —
    for any prompt shown once `_start_stdin_reader` already owns stdin."""

    def read_line(prompt: str = "") -> str:
        print(prompt, end="", flush=True)
        line = line_queue.get()
        if line is _STDIN_CLOSED:
            raise EOFError
        return line

    return read_line


def _make_cancel_check(line_queue: "queue.Queue") -> Callable[[], Optional[str]]:
    """A `cancel_check` for `ChatSession.send` — see `Agent._run_loop`
    for exactly when this gets consulted (once per step, between model
    calls, never mid-flight of a tool call already running).

    Fires the moment a new line is waiting in ``line_queue`` — that line
    becomes the pending message. EOF mid-turn is deliberately *not*
    treated as an interrupt: it's put back for the REPL loop's own next
    read to see, so the in-flight turn runs to its natural end and the
    session then ends normally on that same EOF, rather than needing a
    special "interrupted by nothing" case.
    """

    def cancel_check() -> Optional[str]:
        try:
            line = line_queue.get_nowait()
        except queue.Empty:
            return None
        if line is _STDIN_CLOSED:
            line_queue.put(_STDIN_CLOSED)
            return None
        return line

    return cancel_check


def _get_next_line(line_queue: "queue.Queue") -> Optional[str]:
    """Block until a line is available, ``None`` on EOF.

    Polls with a short timeout rather than blocking indefinitely:
    `_start_stdin_reader`'s thread is the one that actually calls
    `input()`, so a real terminal's Ctrl-C — delivered by Python only to
    the main thread — would otherwise have nothing to interrupt here.
    """
    while True:
        try:
            line = line_queue.get(timeout=0.2)
        except queue.Empty:
            continue
        return None if line is _STDIN_CLOSED else line


def _chat_scan(
    cmd_args: list[str],
    *,
    project_root: str,
    router: Optional[ModelRouter],
    context_optimizer: Optional[ContextOptimizer],
    model: Optional[str],
    event_log_path: Optional[str],
) -> str:
    """``/scan [path]`` — same engine `compy scan` uses, merged into the
    project's one findings.json instead of a separate `--findings-json`
    per invocation (see `merge_findings`), since a chat session has no
    equivalent of re-passing that flag."""
    if len(cmd_args) > 1:
        return "Usage: /scan [path]"
    scan_target = cmd_args[0] if cmd_args else project_root

    summary = run_scan(
        scan_target,
        router=router,
        context_optimizer=context_optimizer,
        model=model,
        event_log_path=event_log_path,
    )
    report_path = Path(project_root) / _CHAT_REPORT_FILENAME
    existing = _load_existing_findings(str(report_path))
    merged = merge_findings(existing, summary.findings) if existing else summary.findings
    report_path.write_text(findings_to_json(merged), encoding="utf-8")

    return (
        f"{format_scan_summary(summary)}\n\n"
        f"Wrote {len(merged)} finding(s) total to {report_path} "
        f"({len(existing)} previously known)."
    )


def _load_finding_by_id(report_path: str, finding_id: str) -> Union[Finding, str]:
    """The finding with this id from ``report_path``, or an error string
    (never raises) if the file can't be read or the id isn't in it —
    both are ordinary usage mistakes from a chat prompt, not bugs."""
    try:
        findings = load_findings(report_path)
    except (OSError, json.JSONDecodeError) as err:
        return f"Could not read {report_path}: {err}"
    matches = [f for f in findings if f.id == finding_id]
    if not matches:
        return f"No finding with id {finding_id!r} in {report_path}"
    return matches[0]


def _chat_scan_fix(
    cmd_args: list[str],
    *,
    project_root: str,
    router: Optional[ModelRouter],
    context_optimizer: Optional[ContextOptimizer],
    model: Optional[str],
    event_log_path: Optional[str],
    mcp_toolset: Optional[MCPToolset],
    auto_approve: bool,
    read_line: Callable[..., str] = input,
) -> str:
    """``/scan-fix <report-path> <finding-id>`` — the same engine
    `compy fix` uses for one finding, reusing this session's own
    interactive approval prompt rather than a separate CLI invocation.
    On a `"fixed"` outcome, updates that finding's status in the report
    in place; `"skipped"`/`"failed"` leave it `"open"`, since nothing
    actually changed.

    Args:
        read_line: Passed through to `_interactive_approve` — `_run_chat`
            supplies its queue-backed substitute, since its background
            reader thread already owns stdin there.
    """
    if len(cmd_args) != 2:
        return "Usage: /scan-fix <report-path> <finding-id>"
    report_path, finding_id = cmd_args
    finding = _load_finding_by_id(report_path, finding_id)
    if isinstance(finding, str):
        return finding

    def _approve(finding: Finding, pending: PendingPatch) -> bool:
        # Mirrors --auto-approve's own scope everywhere else in this CLI:
        # only ever apply_patch, never a silent extension of trust to an
        # untrusted MCP server's tool.
        if auto_approve and pending.tool_name == "apply_patch":
            return True
        return _interactive_approve(finding, pending, read_line=read_line)

    result = fix_finding(
        finding,
        project_root,
        approve_fn=_approve,
        router=router,
        context_optimizer=context_optimizer,
        model=model,
        event_log_path=event_log_path,
        mcp_toolset=mcp_toolset,
    )

    if result.outcome == "fixed":
        findings = load_findings(report_path)
        findings = [
            replace(f, status="fixed") if f.id == finding_id else f for f in findings
        ]
        Path(report_path).write_text(findings_to_json(findings), encoding="utf-8")

    return format_fix_summary(FixSummary(results=[result]))


def _chat_scan_verify(
    cmd_args: list[str],
    *,
    project_root: str,
    router: Optional[ModelRouter],
    context_optimizer: Optional[ContextOptimizer],
    model: Optional[str],
    event_log_path: Optional[str],
) -> str:
    """``/scan-verify <report-path> <finding-id>`` — for a finding fixed
    by hand, outside `/scan-fix`'s own approval flow: re-checks whether
    the issue is actually gone (`verify_finding`) and, if so, marks it
    `"fixed"` in the report. Leaves it `"open"` (never guesses) if the
    check is inconclusive."""
    if len(cmd_args) != 2:
        return "Usage: /scan-verify <report-path> <finding-id>"
    report_path, finding_id = cmd_args
    finding = _load_finding_by_id(report_path, finding_id)
    if isinstance(finding, str):
        return finding

    still_present, explanation = verify_finding(
        finding,
        project_root,
        router=router,
        context_optimizer=context_optimizer,
        model=model,
        event_log_path=event_log_path,
    )

    if still_present:
        return f"[{finding_id}] Still present: {explanation}\nStatus left as 'open' in {report_path}."

    findings = load_findings(report_path)
    findings = [replace(f, status="fixed") if f.id == finding_id else f for f in findings]
    Path(report_path).write_text(findings_to_json(findings), encoding="utf-8")
    return f"[{finding_id}] Resolved: {explanation}\nStatus updated to 'fixed' in {report_path}."


def _run_chat(args: argparse.Namespace) -> int:
    budget_kwargs = {}
    if args.max_cost is not None:
        budget_kwargs["max_cost_usd"] = args.max_cost
    if args.max_steps is not None:
        budget_kwargs["max_steps"] = args.max_steps
    if args.max_wall_clock is not None:
        budget_kwargs["max_wall_clock_seconds"] = args.max_wall_clock
    if args.session_max_cost is not None:
        budget_kwargs["session_max_cost_usd"] = _none_if_disabled(args.session_max_cost)
    if args.session_max_turns is not None:
        budget_kwargs["session_max_turns"] = _none_if_disabled(args.session_max_turns)
    if args.session_max_wall_clock is not None:
        budget_kwargs["session_max_wall_clock_seconds"] = _none_if_disabled(
            args.session_max_wall_clock
        )

    # The prefix prints lazily, on the first chunk actually streamed --
    # so a turn that streams no text (a pure tool-call error, a refusal)
    # or never even starts (a session-budget refusal) never leaves a bare
    # "assistant> " with nothing after it.
    stream_state = {"started": False}

    def _print_stream_chunk(text: str) -> None:
        if not stream_state["started"]:
            print("\nassistant> ", end="", flush=True)
            stream_state["started"] = True
        print(text, end="", flush=True)

    # One background thread owns stdin for the rest of this session (see
    # `_start_stdin_reader`) — everything that used to call `input()`
    # directly reads from this queue instead, so a new line can be
    # noticed while a turn is still actively running, not just at the
    # "you> " prompt between turns.
    line_queue = _start_stdin_reader()
    queued_read_line = _queued_read_line(line_queue)
    cancel_check = _make_cancel_check(line_queue)

    def _chat_approve_fn(pending: PendingChatApproval) -> bool:
        # --auto-approve only ever concerns apply_patch (task-mode-style
        # autonomy over this session's own file edits); an untrusted MCP
        # server's tool is a different trust decision and always goes
        # through the real prompt, regardless of this flag.
        if args.auto_approve and pending.tool_name == "apply_patch":
            return True
        return _interactive_chat_approve(pending, read_line=queued_read_line)

    router = _router_from_args(args)
    context_optimizer = _optimizer_from_args(args)
    mcp_toolset = _mcp_toolset_from_args(args)
    try:
        session = ChatSession(
            args.project_root,
            router=router,
            context_optimizer=context_optimizer,
            model=args.model,
            auto_approve=args.auto_approve,
            event_log_path=args.event_log,
            stream_callback=_print_stream_chunk if args.stream else None,
            confine_command_paths=args.confine_command_paths,
            mcp_toolset=mcp_toolset,
            **budget_kwargs,
        )

        print(
            "Chat session started. Type /exit to quit, /cost for running "
            "totals, /scan [path] to scan for issues, /scan-fix <report> "
            "<id> to fix one, /scan-verify <report> <id> to record a "
            "manual fix, /help to list these again. While a turn is "
            "running, type a new message and press Enter to interrupt it "
            "and redirect — it stops at the next safe point, not "
            "mid-tool-call."
        )
        pending_inputs: list[str] = []
        while True:
            if pending_inputs:
                # Already known -- either the message that interrupted
                # the previous turn, or a line the background reader
                # grabbed ahead of the turn it was meant for (drained
                # below, so it lands here instead). Skip straight to
                # processing it rather than blocking for a fresh line.
                user_input = pending_inputs.pop(0)
            else:
                # Printed here, not by the background reader (which calls
                # the real `input()` with no prompt of its own) -- so it
                # appears once per turn boundary, exactly where it did
                # before this reader thread existed, rather than reprinting
                # while a turn is actively running and interruptible.
                print("\nyou> ", end="", flush=True)
                try:
                    line = _get_next_line(line_queue)
                except KeyboardInterrupt:
                    print()
                    break
                if line is None:
                    print()
                    break
                user_input = line.strip()

            if not user_input:
                continue

            if user_input.startswith("/"):
                try:
                    command, *cmd_args = shlex.split(user_input)
                except ValueError as err:
                    print(f"Could not parse that command: {err}")
                    continue

                if command in ("/exit", "/quit"):
                    break
                if command == "/cost":
                    print(_format_running_totals(session.summary()))
                    continue
                if command == "/help":
                    print(
                        "/exit, /quit — end the session\n"
                        "/cost — running token/cost totals\n"
                        "/scan [path] — scan for issues, merged into "
                        f"{Path(args.project_root) / _CHAT_REPORT_FILENAME}\n"
                        "/scan-fix <report-path> <finding-id> — propose "
                        "and, on approval, apply that finding's fix\n"
                        "/scan-verify <report-path> <finding-id> — check "
                        "whether a finding you fixed by hand is actually "
                        "resolved, and update its status if so\n"
                        f"/remember <note> — record a note in "
                        f"{Path(args.project_root) / MEMORY_FILENAME}, read "
                        "into every future compy do/fix/chat run in this "
                        "project (effective immediately in this session too)"
                    )
                    continue
                if command == "/remember":
                    note = " ".join(cmd_args).strip()
                    if not note:
                        print("Usage: /remember <note to remember for future sessions>")
                        continue
                    path = session.remember(note)
                    print(f"Remembered in {path}.")
                    continue
                if command == "/scan":
                    print(
                        _chat_scan(
                            cmd_args,
                            project_root=args.project_root,
                            router=router,
                            context_optimizer=context_optimizer,
                            model=args.model,
                            event_log_path=args.event_log,
                        )
                    )
                    continue
                if command == "/scan-fix":
                    print(
                        _chat_scan_fix(
                            cmd_args,
                            project_root=args.project_root,
                            router=router,
                            context_optimizer=context_optimizer,
                            model=args.model,
                            event_log_path=args.event_log,
                            mcp_toolset=mcp_toolset,
                            auto_approve=args.auto_approve,
                            read_line=queued_read_line,
                        )
                    )
                    continue
                if command == "/scan-verify":
                    print(
                        _chat_scan_verify(
                            cmd_args,
                            project_root=args.project_root,
                            router=router,
                            context_optimizer=context_optimizer,
                            model=args.model,
                            event_log_path=args.event_log,
                        )
                    )
                    continue
                print(f"Unknown command: {command!r}. Type /help for the list.")
                continue

            # Anything the reader thread already grabbed ahead of time
            # (it runs continuously, independent of this loop's own pace)
            # belongs to a later prompt, not a live interrupt of the turn
            # about to start — drained here so `cancel_check` only ever
            # sees a line that arrives while this turn is actually
            # running, never one that was already waiting before it began.
            while True:
                try:
                    look_ahead = line_queue.get_nowait()
                except queue.Empty:
                    break
                if look_ahead is _STDIN_CLOSED:
                    line_queue.put(_STDIN_CLOSED)  # let the next real read see it
                    break
                pending_inputs.append(look_ahead)

            stream_state["started"] = False
            try:
                state = session.send(
                    user_input, approve_fn=_chat_approve_fn, cancel_check=cancel_check
                )
            except KeyboardInterrupt:
                # Ctrl-C during an active turn -- a hard stop, distinct
                # from the type-and-Enter interrupt above. Ends the
                # session rather than leaving a turn half-resolved.
                print("\n[Stopped by Ctrl-C]")
                break
            if session.session_budget_exceeded is not None:
                # A session-wide ceiling was reached, by this turn or an
                # earlier one -- no turn was attempted, and none after this
                # would be either, so stop prompting rather than bounce every
                # further message off the same refusal.
                print(f"\n[BUDGET_EXCEEDED] {session.session_budget_exceeded}")
                break
            if state.status is RunStatus.INTERRUPTED:
                if stream_state["started"]:
                    print()  # close whatever was streamed before the interrupt
                print("\n[Interrupted — continuing with your new message]")
                print(_format_running_totals(session.summary()))
                pending_inputs.insert(0, (state.pending_message or "").strip())
                continue
            if stream_state["started"]:
                print()  # close the line streamed chunks were printed onto
            elif state.final_answer:
                print(f"\nassistant> {state.final_answer}")
            elif state.status.value != "COMPLETE":
                print(f"\n[{state.status.value}] This turn did not complete normally.")
            print(_format_running_totals(session.summary()))

        print("\n" + format_chat_summary(session.summary()))
        return 0
    finally:
        if mcp_toolset is not None:
            mcp_toolset.close()


#: Every real subcommand name — used only to decide whether a bare
#: ``compy`` invocation (no subcommand at all) should default to `chat`,
#: not to validate input (argparse itself rejects an unknown one).
_KNOWN_COMMANDS = {"do", "scan", "fix", "chat", "remember"}


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Entry point installed as the ``compy`` console script.

    A bare ``compy`` (or ``compy`` followed only by flags, no
    subcommand) defaults to ``compy chat`` — the interactive session is
    the primary, discoverable surface; ``do``/``scan``/``fix`` stay
    available as their own subcommands for scripting, and as `/scan`,
    `/scan-fix`, `/scan-verify` from inside chat itself (see `_run_chat`).
    """
    argv = list(argv if argv is not None else sys.argv[1:])
    if argv and (argv[0] in _KNOWN_COMMANDS or argv[0] in ("-h", "--help")):
        pass  # an explicit subcommand, or top-level --help: leave as given
    else:
        argv = ["chat", *argv]

    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "do":
        return _run_do(args)
    if args.command == "scan":
        return _run_scan(args)
    if args.command == "fix":
        return _run_fix(args)
    if args.command == "chat":
        return _run_chat(args)
    if args.command == "remember":
        return _run_remember(args)
    parser.error(f"Unknown command: {args.command}")  # pragma: no cover
    return 2  # pragma: no cover


if __name__ == "__main__":
    sys.exit(main())
