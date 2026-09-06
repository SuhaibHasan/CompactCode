"""Command-line entry point: ``agent do "<task description>"``.

Thin argument-parsing and formatting layer over
:func:`agentmeshai.task_mode.run_task` — nothing here decides how the
task gets done; it only turns CLI flags into that function's arguments
and its :class:`~agentmeshai.task_mode.TaskSummary` back into readable
output.
"""

from __future__ import annotations

import argparse
import sys
from typing import Optional, Sequence

from .context_compression import ContextOptimizer
from .router import ModelRouter, RouterSettings
from .task_mode import (
    DEFAULT_MAX_COST_USD,
    DEFAULT_MAX_STEPS,
    DEFAULT_MAX_WALL_CLOCK_SECONDS,
    TaskSummary,
    run_task,
)

__all__ = ["build_parser", "format_summary", "main"]


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level ``agent`` CLI parser."""
    parser = argparse.ArgumentParser(
        prog="agent", description="A coding agent built on agentmeshai."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    _add_do_subcommand(subparsers)
    return parser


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
        "--model",
        default=None,
        help="Model to use. With --router-settings, forces this model "
        "instead of the router's own default; without it, sets the "
        "model directly (default: claude-sonnet-5).",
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
        help="Disable context compression for this task.",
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


def format_summary(summary: TaskSummary) -> str:
    """Render a :class:`~agentmeshai.task_mode.TaskSummary` for humans."""
    lines = [f"Status: {summary.status}"]
    if summary.budget_exceeded:
        lines.append(
            "Budget limit reached before the task finished — stopped "
            "here rather than continuing past it."
        )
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


def _run_do(args: argparse.Namespace) -> int:
    budget_kwargs = {}
    if args.max_cost is not None:
        budget_kwargs["max_cost_usd"] = args.max_cost
    if args.max_steps is not None:
        budget_kwargs["max_steps"] = args.max_steps
    if args.max_wall_clock is not None:
        budget_kwargs["max_wall_clock_seconds"] = args.max_wall_clock

    router = None
    if args.router_settings:
        settings = RouterSettings.from_file(args.router_settings)
        router = ModelRouter(settings, metrics_path=args.metrics)

    context_optimizer = (
        ContextOptimizer(metrics_path=args.metrics) if args.optimize else None
    )

    summary = run_task(
        args.task,
        args.project_root,
        router=router,
        context_optimizer=context_optimizer,
        model=args.model,
        event_log_path=args.event_log,
        **budget_kwargs,
    )
    print(format_summary(summary))
    return 0 if summary.status == "COMPLETE" else 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Entry point installed as the ``agent`` console script."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "do":
        return _run_do(args)
    parser.error(f"Unknown command: {args.command}")  # pragma: no cover
    return 2  # pragma: no cover


if __name__ == "__main__":
    sys.exit(main())
