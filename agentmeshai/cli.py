"""Command-line entry point: the ``agent`` console script.

Thin argument-parsing and formatting layer over
:func:`agentmeshai.task_mode.run_task` (``agent do``) and
:func:`agentmeshai.scan_mode.run_scan` (``agent scan``) — nothing here
decides how a task gets done or a scan gets run; it only turns CLI flags
into those functions' arguments and their summary dataclasses back into
readable output.
"""

from __future__ import annotations

import argparse
import sys
from typing import Optional, Sequence

from .context_compression import ContextOptimizer
from .router import ModelRouter, RouterSettings
from .scan_mode import (
    DEFAULT_MAX_COST_USD as SCAN_DEFAULT_MAX_COST_USD,
    DEFAULT_MAX_FILES,
    DEFAULT_PATTERN,
    ScanSummary,
    run_scan,
)
from .task_mode import (
    DEFAULT_MAX_COST_USD,
    DEFAULT_MAX_STEPS,
    DEFAULT_MAX_WALL_CLOCK_SECONDS,
    TaskSummary,
    run_task,
)

__all__ = ["build_parser", "format_scan_summary", "format_summary", "main"]


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level ``agent`` CLI parser."""
    parser = argparse.ArgumentParser(
        prog="agent", description="A coding agent built on agentmeshai."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    _add_do_subcommand(subparsers)
    _add_scan_subcommand(subparsers)
    return parser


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


# ---------------------------------------------------------------------------
# `agent do`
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
    _add_router_and_optimizer_args(parser)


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

    summary = run_task(
        args.task,
        args.project_root,
        router=_router_from_args(args),
        context_optimizer=_optimizer_from_args(args),
        model=args.model,
        event_log_path=args.event_log,
        **budget_kwargs,
    )
    print(format_summary(summary))
    return 0 if summary.status == "COMPLETE" else 1


# ---------------------------------------------------------------------------
# `agent scan`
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

    with open(args.findings_json, "w", encoding="utf-8") as handle:
        handle.write(summary.to_findings_json())

    print(format_scan_summary(summary))
    print(f"\nWrote {len(summary.findings)} finding(s) to {args.findings_json}")
    return 0 if summary.status == "COMPLETE" else 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Entry point installed as the ``agent`` console script."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "do":
        return _run_do(args)
    if args.command == "scan":
        return _run_scan(args)
    parser.error(f"Unknown command: {args.command}")  # pragma: no cover
    return 2  # pragma: no cover


if __name__ == "__main__":
    sys.exit(main())
