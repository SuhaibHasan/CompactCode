"""Scan mode: `compy scan [path]` — a task-graph code review.

Unlike task mode (one agent looping over one goal), scan mode is
genuinely parallel work, so it uses
:class:`~agentmeshai.orchestrator.Orchestrator`'s task graph instead of
the single-agent loop: one independent "scan" node per file, feeding into
one "aggregate" node that merges and deduplicates findings across every
file, feeding into one "report" node that renders the human-readable
summary. The graph shape is hand-wired here in Python (which files become
which nodes, how they depend on each other) — only each node's actual
review work is left to the model.

Scan nodes are read-only by construction, not just by prompt: they are
built with a registry holding nothing but ``read_file`` — the model is
never even offered ``write_file``/``apply_patch``/``run_command``, so it
cannot modify anything even if it tried. Scan mode never applies fixes;
that is a later build step's job (``compy fix``), reading the
``findings.json`` this one produces.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Union

from .context_compression import ContextOptimizer
from .event_log import EventLog
from .guardrails import BudgetGuard
from .models import AgentConfig, ToolSchema
from .orchestrator import Orchestrator, TaskNode
from .registry import ToolRegistry
from .router import ModelRouter
from .tools.filesystem import FileEditingTools
from .tools.search import register_search_tools

__all__ = [
    "DEFAULT_MAX_COST_USD",
    "DEFAULT_MAX_FILES",
    "DEFAULT_MODEL",
    "DEFAULT_PATTERN",
    "Finding",
    "ScanSummary",
    "discover_files",
    "run_scan",
]

#: Model used when no router/override applies.
DEFAULT_MODEL = "claude-sonnet-5"

#: Sane defaults for a scan — many small, cheap calls, not one long one.
DEFAULT_MAX_COST_USD = 3.0
DEFAULT_NODE_MAX_STEPS = 5
DEFAULT_NODE_MAX_COST_USD = 0.50
DEFAULT_NODE_MAX_WALL_CLOCK_SECONDS = 120.0
DEFAULT_MAX_FILES = 20
DEFAULT_PATTERN = "**/*.py"

_EXCLUDED_DIR_NAMES = {
    ".git",
    "__pycache__",
    ".venv",
    "venv",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "node_modules",
    "dist",
    "build",
}

_KNOWN_SEVERITIES = {"critical", "high", "medium", "low"}

_SCAN_SYSTEM_PROMPT = (
    "You are a careful code reviewer. You will be given one file to "
    "review, via read_file. Look for real bugs, security issues (e.g. "
    "hardcoded secrets or credentials, injection risks), and code "
    "smells (e.g. unused imports, bare except clauses, dead code). Read "
    "the file with read_file; glob_files/search_text are also available "
    "if you need to check something elsewhere first (e.g. whether a "
    "secret appears in other files too, or how a function is used "
    "elsewhere) before deciding on a finding. Then respond with ONLY a "
    "JSON array (no other text, no markdown code fence) of findings, "
    'each shaped exactly as: {"file": "<path as given>", "line_range": '
    '[start, end], "severity": "critical|high|medium|low", '
    '"description": "...", "suggested_fix": "..."}. Return [] if you '
    "find nothing worth flagging. Do not invent issues that aren't "
    "really there."
)

_AGGREGATE_SYSTEM_PROMPT = (
    "You are merging code-review findings gathered independently from "
    "several files. You will be given each file's raw JSON findings "
    "list. Combine them into ONE JSON array, removing exact duplicates "
    "and near-duplicates (the same underlying issue reported more than "
    "once). Keep each finding's file, line_range, severity, "
    "description, and suggested_fix as given — do not invent new "
    'issues and do not drop real ones. Add a short "id" field to each '
    '(e.g. "F1", "F2", ...). Respond with ONLY the merged JSON array, '
    "no other text and no markdown code fence."
)

_REPORT_SYSTEM_PROMPT = (
    "You will be given a merged JSON array of code-review findings, "
    "each with an id. Render a clear, human-readable terminal report: "
    "group findings by severity (critical, then high, then medium, "
    "then low), and under each group list every finding as its id, "
    "file:line_range, description, and suggested fix. If the array is "
    "empty, say plainly that no issues were found."
)


@dataclass
class Finding:
    """One code-review finding.

    Attributes:
        id: Assigned in Python after the aggregate node runs (``F1``,
            ``F2``, ...) — never trusted from the model's own output, so
            ``findings.json`` is always internally consistent even if a
            model-assigned id was missing or duplicated.
        file: Path as given to the scan node (project-relative).
        line_range: ``[start, end]``, 1-indexed and inclusive.
        severity: One of ``critical``/``high``/``medium``/``low``.
        description: What the issue is.
        suggested_fix: A short summary of how to fix it — never applied
            automatically; that's a later build step's job.
    """

    id: str
    file: str
    line_range: list[int]
    severity: str
    description: str
    suggested_fix: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "file": self.file,
            "line_range": self.line_range,
            "severity": self.severity,
            "description": self.description,
            "suggested_fix": self.suggested_fix,
        }


@dataclass
class ScanSummary:
    """What one scan-mode run produced.

    Attributes:
        status: ``"COMPLETE"`` if the report node finished;
            ``"BUDGET_EXCEEDED"`` if any node hit a budget ceiling;
            ``"INCOMPLETE"`` otherwise (e.g. every scan node failed, so
            aggregate/report never had input to run against).
        files_scanned: Every file a scan node was assigned, in order.
        findings: Parsed, deduplicated, Python-assigned-id findings.
        report_text: The report node's own rendered summary.
        parse_errors: Node ids whose output couldn't be parsed as the
            JSON they were asked for — not fatal, but worth surfacing.
        total_input_tokens: Summed across every model call this scan made.
        total_output_tokens: Summed across every model call this scan made.
        total_cost_usd: This scan's own running total (an estimate, not
            a billed amount).
        tokens_before_compression: Summed from this scan's own metrics,
            when a `ContextOptimizer` was configured — ``0`` otherwise.
        tokens_after_compression: As above.
    """

    status: str
    files_scanned: list[str]
    findings: list[Finding]
    report_text: str
    parse_errors: list[str] = field(default_factory=list)
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_cost_usd: float = 0.0
    tokens_before_compression: int = 0
    tokens_after_compression: int = 0

    def to_findings_json(self) -> str:
        """Render :attr:`findings` as the machine-readable ``findings.json`` body."""
        return json.dumps([finding.to_dict() for finding in self.findings], indent=2)


def discover_files(
    root: Union[str, Path],
    *,
    pattern: str = DEFAULT_PATTERN,
    max_files: int = DEFAULT_MAX_FILES,
) -> list[Path]:
    """Find files to scan under ``root``, skipping common noise directories.

    Args:
        root: Directory to search.
        pattern: Glob pattern, relative to ``root``.
        max_files: Cap on how many files to return — a scan is one node
            per file, so this bounds the cost of one invocation.

    Returns:
        Matching file paths, sorted for a deterministic node order,
        capped at ``max_files``.
    """
    root = Path(root).resolve()
    candidates = []
    for path in root.glob(pattern):
        if not path.is_file():
            continue
        relative_parts = path.relative_to(root).parts
        if any(part in _EXCLUDED_DIR_NAMES for part in relative_parts):
            continue
        candidates.append(path)
    return sorted(candidates)[:max_files]


def _read_only_registry(project_root: Union[str, Path]) -> ToolRegistry:
    """A registry holding only read-only tools — scan nodes cannot modify
    anything. glob_files/search_text are safe to include here for exactly
    that reason: neither can mutate the filesystem any more than read_file
    can."""
    registry = ToolRegistry()
    tools = FileEditingTools(project_root)
    registry.register(
        ToolSchema(
            name="read_file",
            description=(
                "Read a file's content, optionally restricted to a line range."
            ),
            params={
                "path": {
                    "type": "string",
                    "description": "Path to the file, relative to the project root.",
                },
                "line_range": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "description": (
                        "Optional [start, end], 1-indexed and inclusive."
                    ),
                },
            },
            required=["path"],
        ),
        tools.read_file,
    )
    register_search_tools(registry, project_root)
    return registry


def _extract_json_array(text: Optional[str]) -> Optional[list[Any]]:
    """Best-effort JSON-array parse of a model's final answer.

    Strips a markdown code fence if the model wrapped its JSON in one
    despite being asked not to. Returns ``None`` (not ``[]``, which
    would mean "parsed, found nothing") if parsing fails.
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
    return parsed if isinstance(parsed, list) else None


def _normalize_finding(raw: Any, index: int) -> Optional[Finding]:
    """Coerce one raw parsed finding into a :class:`Finding`, or ``None`` if unusable."""
    if not isinstance(raw, dict):
        return None
    file = raw.get("file")
    if not isinstance(file, str) or not file:
        return None

    line_range = raw.get("line_range")
    if (
        not isinstance(line_range, list)
        or len(line_range) != 2
        or not all(isinstance(n, int) for n in line_range)
    ):
        line_range = [0, 0]

    severity = raw.get("severity")
    if severity not in _KNOWN_SEVERITIES:
        severity = "medium"

    return Finding(
        id=f"F{index + 1}",
        file=file,
        line_range=list(line_range),
        severity=severity,
        description=str(raw.get("description", "")),
        suggested_fix=str(raw.get("suggested_fix", "")),
    )


def _agent_factory_for(
    *,
    scan_node_ids: set[str],
    scan_registry: ToolRegistry,
    empty_registry: ToolRegistry,
    client: Any,
    router: Optional[ModelRouter],
    context_optimizer: Optional[ContextOptimizer],
):
    """Build the real per-node-type agent factory scan mode runs with.

    Scan nodes get the read-only registry; aggregate/report get an empty
    one (no tools offered at all — they only reason over interpolated
    text). Every node shares the same client/router/optimizer, unlike a
    test factory that might can different responses per node id.
    """
    from .agent import Agent  # local import: avoids a module cycle with orchestrator

    def factory(task_node: TaskNode, _registry: ToolRegistry) -> Any:
        registry = scan_registry if task_node.id in scan_node_ids else empty_registry
        return Agent(
            task_node.agent_config,
            registry,
            client=client,
            router=router,
            context_optimizer=context_optimizer,
        )

    return factory


def _make_agent_config(
    node_id: str, system_prompt: str, *, model: Optional[str], router: Optional[ModelRouter]
) -> AgentConfig:
    return AgentConfig(
        name=node_id,
        model=model or DEFAULT_MODEL,
        system_prompt=system_prompt,
        max_steps=DEFAULT_NODE_MAX_STEPS,
        max_cost_usd=DEFAULT_NODE_MAX_COST_USD,
        max_wall_clock_seconds=DEFAULT_NODE_MAX_WALL_CLOCK_SECONDS,
        requires_approval_for=[],
        model_override=model if router is not None else None,
    )


def run_scan(
    project_root: Union[str, Path],
    *,
    pattern: str = DEFAULT_PATTERN,
    max_files: int = DEFAULT_MAX_FILES,
    client: Any = None,
    router: Optional[ModelRouter] = None,
    context_optimizer: Optional[ContextOptimizer] = None,
    model: Optional[str] = None,
    max_cost_usd: float = DEFAULT_MAX_COST_USD,
    event_log_path: Optional[Union[str, Path]] = None,
    agent_factory: Optional[Callable[[TaskNode, ToolRegistry], Any]] = None,
) -> ScanSummary:
    """Scan every matching file under ``project_root`` for issues.

    Hand-wires one "scan" `TaskNode` per discovered file (parallel,
    independent), one "aggregate" node depending on all of them, and one
    "report" node depending on aggregate — then runs the whole graph as
    one `Orchestrator` run.

    Args:
        project_root: Directory to scan and to sandbox `read_file` to.
        pattern: Glob pattern (relative to `project_root`) selecting
            files to scan.
        max_files: Cap on how many files become scan nodes.
        client: Anthropic client for the direct (non-routed) path.
        router: Enables model routing for every node. Omitted (the
            default) means every node talks directly to `client`.
        context_optimizer: Enables tool-result compression for every
            node — this is the highest-token-volume mode, so wiring one
            in matters more here than in task mode. Omitted (the
            default) means every `read_file` result goes to the model
            untouched.
        model: Model for every node. With no router, sets `AgentConfig.model`
            directly; with one, forces this model over the router's own
            default (omit to let the router's default apply).
        max_cost_usd: Hard USD ceiling for the *whole scan* (the
            orchestration-level budget, on top of each node's own small
            one) — the "sane default" for this mode, pass a different
            value to override it.
        event_log_path: JSONL file to record this scan to, for later
            replay.
        agent_factory: Override the real per-node-type factory this
            function builds by default — the seam tests use to supply
            per-node canned responses instead of one shared client.

    Returns:
        A summary of what was found, regardless of whether every node
        finished — a hit budget is reported here, never hidden.
    """
    files = discover_files(project_root, pattern=pattern, max_files=max_files)
    project_root = Path(project_root).resolve()

    scan_node_ids = [f"scan_{index}" for index in range(len(files))]
    if agent_factory is None:
        agent_factory = _agent_factory_for(
            scan_node_ids=set(scan_node_ids),
            scan_registry=_read_only_registry(project_root),
            empty_registry=ToolRegistry(),
            client=client,
            router=router,
            context_optimizer=context_optimizer,
        )

    orchestrator = Orchestrator(
        budget_guard=BudgetGuard(max_cost_usd=max_cost_usd),
        event_log_path=event_log_path,
        agent_factory=agent_factory,
    )

    path_by_node_id: dict[str, Path] = {}
    for node_id, path in zip(scan_node_ids, files):
        path_by_node_id[node_id] = path
        relative = path.relative_to(project_root)
        orchestrator.add_task(
            TaskNode(
                id=node_id,
                agent_config=_make_agent_config(
                    node_id, _SCAN_SYSTEM_PROMPT, model=model, router=router
                ),
                goal_template=(
                    f"Review the file at path {relative} using read_file, "
                    f"then report findings as instructed."
                ),
            )
        )

    aggregate_sections = "\n\n".join(
        f"File {path_by_node_id[node_id].relative_to(project_root)}:\n"
        f"{{{node_id}.output}}"
        for node_id in scan_node_ids
    )
    orchestrator.add_task(
        TaskNode(
            id="aggregate",
            agent_config=_make_agent_config(
                "aggregate", _AGGREGATE_SYSTEM_PROMPT, model=model, router=router
            ),
            goal_template=(
                "Here are each file's raw findings JSON:\n\n"
                f"{aggregate_sections}\n\n"
                "Merge and deduplicate them into one JSON array, as instructed."
            )
            if scan_node_ids
            else "No files were scanned. Respond with an empty JSON array: []",
            depends_on=list(scan_node_ids),
        )
    )
    orchestrator.add_task(
        TaskNode(
            id="report",
            agent_config=_make_agent_config(
                "report", _REPORT_SYSTEM_PROMPT, model=model, router=router
            ),
            goal_template=(
                "Here is the merged findings JSON (already has ids assigned):\n"
                "{aggregate.output}\n\nRender the human-readable report as instructed."
            ),
            depends_on=["aggregate"],
        )
    )

    results = orchestrator.run(ToolRegistry())
    return _summarize(
        results,
        log=orchestrator.last_event_log,
        files=[str(path.relative_to(project_root)) for path in files],
        metrics_path=context_optimizer.metrics_path if context_optimizer else None,
        expected_run_ids={
            f"task:{node_id}" for node_id in [*scan_node_ids, "aggregate", "report"]
        },
    )


def _summarize(
    results: dict[str, Any],
    *,
    log: Optional[EventLog],
    files: list[str],
    metrics_path: Optional[Path],
    expected_run_ids: set[str],
) -> ScanSummary:
    from .models import EventType, RunStatus  # local: keeps module import order simple

    total_input_tokens = 0
    total_output_tokens = 0
    total_cost_usd = 0.0
    # A per-node budget breach shows up on that node's own RunState; an
    # orchestration-level (global) breach never does — it is only ever
    # recorded as an event against the shared log, agent_name
    # "orchestrator" (see Orchestrator._execute's within_budget closure).
    # Both count as this scan having hit its budget.
    budget_exceeded = bool(
        log is not None
        and any(event.type is EventType.BUDGET_EXCEEDED for event in log.get_events())
    )

    for state in results.values():
        total_cost_usd += state.total_cost_usd
        for event in state.events:
            if event.type is EventType.LLM_CALL and event.payload.get("phase") == "response":
                total_input_tokens += event.payload.get("input_tokens", 0)
                total_output_tokens += event.payload.get("output_tokens", 0)

    aggregate_state = results.get("aggregate")
    report_state = results.get("report")
    parse_errors: list[str] = []

    findings: list[Finding] = []
    if aggregate_state is not None and aggregate_state.status is RunStatus.COMPLETE:
        raw_findings = _extract_json_array(aggregate_state.final_answer)
        if raw_findings is None:
            parse_errors.append("aggregate")
        else:
            for index, raw in enumerate(raw_findings):
                finding = _normalize_finding(raw, index)
                if finding is not None:
                    findings.append(finding)

    for node_id, state in results.items():
        if node_id in ("aggregate", "report"):
            continue
        if state.status is RunStatus.COMPLETE and _extract_json_array(state.final_answer) is None:
            parse_errors.append(node_id)

    if report_state is not None and report_state.status is RunStatus.COMPLETE:
        status = "COMPLETE"
        report_text = report_state.final_answer or ""
    elif budget_exceeded:
        status = "BUDGET_EXCEEDED"
        report_text = ""
    else:
        status = "INCOMPLETE"
        report_text = ""

    tokens_before_compression = 0
    tokens_after_compression = 0
    if metrics_path is not None:
        path = Path(metrics_path)
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                record = json.loads(line)
                if (
                    record.get("kind") == "tool_compression"
                    and record.get("run_id") in expected_run_ids
                ):
                    tokens_before_compression += record.get("tokens_before", 0)
                    tokens_after_compression += record.get("tokens_after", 0)

    return ScanSummary(
        status=status,
        files_scanned=files,
        findings=findings,
        report_text=report_text,
        parse_errors=parse_errors,
        total_input_tokens=total_input_tokens,
        total_output_tokens=total_output_tokens,
        total_cost_usd=total_cost_usd,
        tokens_before_compression=tokens_before_compression,
        tokens_after_compression=tokens_after_compression,
    )
