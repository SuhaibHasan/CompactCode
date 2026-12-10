"""End-to-end tests for scan mode (Step 5): the scan/aggregate/report task
graph, `run_scan`, and the `compy scan` CLI.

Scan nodes run concurrently (it's a task graph precisely because this is
genuinely parallel work), so — following this repo's own established
pattern in tests/test_orchestrator.py — every test supplies a custom
`agent_factory` that builds a dedicated fake client *per node id*, rather
than one shared response queue whose order a thread pool can't guarantee.
No real API call anywhere.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from agentmeshai.agent import Agent
from agentmeshai.context_compression import ContextOptimizer
from agentmeshai.registry import ToolRegistry
from agentmeshai.scan_mode import (
    Finding,
    ScanSummary,
    _extract_json_array,
    _extract_json_object,
    _normalize_finding,
    _read_only_registry,
    discover_files,
    findings_to_json,
    merge_findings,
    run_scan,
    verify_finding,
)
from tests.test_agent import FakeClient, FakeResponse, text_block, tool_use_block


def make_factory(responses_by_node_id: dict[str, list], *, project_root):
    """Build a per-node-id fake client factory, tolerating node evaluation order.

    Builds its own per-node-type registry rather than trusting the
    `tool_registry` Orchestrator passes to the factory — `run_scan`
    always calls `orchestrator.run(ToolRegistry())` with an empty
    placeholder when a custom `agent_factory` is supplied, since its own
    real factory (see `_agent_factory_for`) ignores that parameter too
    and builds its own internally. A factory that used the passed-in
    registry directly would silently get an empty one for every node.
    """
    scan_registry = _read_only_registry(project_root)
    empty_registry = ToolRegistry()

    def factory(task_node, _tool_registry: ToolRegistry) -> Agent:
        registry = scan_registry if task_node.id.startswith("scan_") else empty_registry
        client = FakeClient(responses_by_node_id[task_node.id])
        return Agent(task_node.agent_config, registry, client=client, sleep_fn=lambda _: None)

    return factory


def findings_json_response(findings: list[dict], *, with_ids: bool = False) -> FakeResponse:
    payload = findings
    return FakeResponse([text_block(json.dumps(payload))], "end_turn")


# ---------------------------------------------------------------------------
# The build sequence's own end-to-end scenario
# ---------------------------------------------------------------------------


def sample_repo_with_planted_issues(tmp_path: Path) -> Path:
    (tmp_path / "bad_module.py").write_text(
        "import os\n"
        "import sys  # unused\n"
        "\n"
        "def risky():\n"
        "    try:\n"
        "        return 1 / 0\n"
        "    except:\n"
        "        pass\n"
    )
    (tmp_path / "secrets.py").write_text(
        "API_KEY = 'sk-ant-hardcoded-1234567890'\n"
        "\n"
        "def get_key():\n"
        "    return API_KEY\n"
    )
    return tmp_path


def test_scan_mode_finds_planted_issues_with_correct_file_and_line_info(tmp_path) -> None:
    project = sample_repo_with_planted_issues(tmp_path)

    factory = make_factory(
        {
            "scan_0": [
                FakeResponse(
                    [tool_use_block("tu_1", "read_file", {"path": "bad_module.py"})],
                    "tool_use",
                ),
                findings_json_response(
                    [
                        {
                            "file": "bad_module.py",
                            "line_range": [2, 2],
                            "severity": "low",
                            "description": "Unused import 'sys'.",
                            "suggested_fix": "Remove the unused import.",
                        },
                        {
                            "file": "bad_module.py",
                            "line_range": [7, 8],
                            "severity": "medium",
                            "description": "Bare except clause swallows all exceptions.",
                            "suggested_fix": "Catch a specific exception type.",
                        },
                    ]
                ),
            ],
            "scan_1": [
                FakeResponse(
                    [tool_use_block("tu_1", "read_file", {"path": "secrets.py"})],
                    "tool_use",
                ),
                findings_json_response(
                    [
                        {
                            "file": "secrets.py",
                            "line_range": [1, 1],
                            "severity": "critical",
                            "description": "Hardcoded API key/secret.",
                            "suggested_fix": "Load the key from an environment variable.",
                        }
                    ]
                ),
            ],
            "aggregate": [
                findings_json_response(
                    [
                        {
                            "id": "F1",
                            "file": "bad_module.py",
                            "line_range": [2, 2],
                            "severity": "low",
                            "description": "Unused import 'sys'.",
                            "suggested_fix": "Remove the unused import.",
                        },
                        {
                            "id": "F2",
                            "file": "bad_module.py",
                            "line_range": [7, 8],
                            "severity": "medium",
                            "description": "Bare except clause swallows all exceptions.",
                            "suggested_fix": "Catch a specific exception type.",
                        },
                        {
                            "id": "F3",
                            "file": "secrets.py",
                            "line_range": [1, 1],
                            "severity": "critical",
                            "description": "Hardcoded API key/secret.",
                            "suggested_fix": "Load the key from an environment variable.",
                        },
                    ]
                )
            ],
            "report": [
                FakeResponse(
                    [
                        text_block(
                            "Critical:\n  F3 secrets.py:1 Hardcoded API key/secret.\n"
                            "Medium:\n  F2 bad_module.py:7-8 Bare except.\n"
                            "Low:\n  F1 bad_module.py:2 Unused import."
                        )
                    ],
                    "end_turn",
                )
            ],
        },
        project_root=project,
    )

    summary = run_scan(project, agent_factory=factory)

    assert summary.status == "COMPLETE"
    assert set(summary.files_scanned) == {"bad_module.py", "secrets.py"}
    assert len(summary.findings) == 3
    assert summary.parse_errors == []

    by_file = {}
    for finding in summary.findings:
        by_file.setdefault(finding.file, []).append(finding)

    # Unused import, correct file/line.
    unused_import = next(f for f in by_file["bad_module.py"] if "unused" in f.description.lower() or "import" in f.description.lower())
    assert unused_import.line_range == [2, 2]

    # Bare except, correct file/line.
    bare_except = next(f for f in by_file["bad_module.py"] if "except" in f.description.lower())
    assert bare_except.line_range == [7, 8]

    # Hardcoded secret, correct file/line.
    secret = by_file["secrets.py"][0]
    assert secret.line_range == [1, 1]
    assert secret.severity == "critical"

    # IDs are Python-assigned, unique, and stable regardless of what the
    # model itself put in the aggregate output.
    assert [f.id for f in summary.findings] == ["F1", "F2", "F3"]

    # findings.json round-trips.
    parsed = json.loads(summary.to_findings_json())
    assert len(parsed) == 3
    assert {f["id"] for f in parsed} == {"F1", "F2", "F3"}

    assert "Critical" in summary.report_text


def test_scan_mode_never_offers_write_or_patch_tools_to_scan_nodes(tmp_path) -> None:
    """Scan nodes are read-only by construction, not just by prompt.

    Uses the real, default agent factory (no custom one) with a single
    file so the whole graph runs strictly sequentially — scan_0, then
    aggregate (depends on it), then report (depends on aggregate) — and
    inspects exactly what each request actually offered the model via
    its `tools` field, straight from the shared fake client's recorded
    calls.
    """
    (tmp_path / "only_file.py").write_text("x = 1\n")
    client = FakeClient(
        [
            FakeResponse([tool_use_block("tu_1", "read_file", {"path": "only_file.py"})], "tool_use"),
            FakeResponse([text_block("[]")], "end_turn"),  # scan_0's final answer
            FakeResponse([text_block("[]")], "end_turn"),  # aggregate's final answer
            FakeResponse([text_block("No issues found.")], "end_turn"),  # report's final answer
        ]
    )

    run_scan(tmp_path, client=client)

    calls = client.messages.calls
    assert len(calls) == 4
    # scan_0's two turns both offer exactly the read-only tools -- never
    # write_file/apply_patch/run_command.
    expected_tools = ["read_file", "glob_files", "search_text"]
    assert [tool["name"] for tool in calls[0]["tools"]] == expected_tools
    assert [tool["name"] for tool in calls[1]["tools"]] == expected_tools
    # aggregate and report are offered no tools at all.
    assert "tools" not in calls[2]
    assert "tools" not in calls[3]


# ---------------------------------------------------------------------------
# Requirement: route through the optimizer, report compression stats
# ---------------------------------------------------------------------------


def test_scan_mode_routes_through_optimizer_and_reports_compression_stats(tmp_path) -> None:
    large_content = "\n".join(
        f"# padding line {i} to cross the token threshold" for i in range(400)
    )
    (tmp_path / "big.py").write_text(large_content + "\ndef f():\n    pass\n")

    # One file only, so the whole graph runs strictly sequentially and a
    # single shared fake client's response queue is unambiguous — the
    # real default agent factory (agent_factory=None) then threads this
    # same context_optimizer through every node, exactly as it would in
    # production.
    fallback_client = FakeClient(
        [FakeResponse([text_block("compressed summary of big.py")], "end_turn")]
    )
    metrics_path = tmp_path / "metrics.jsonl"
    optimizer = ContextOptimizer(metrics_path=metrics_path, client=fallback_client)

    client = FakeClient(
        [
            FakeResponse([tool_use_block("tu_1", "read_file", {"path": "big.py"})], "tool_use"),
            findings_json_response([]),  # scan_0's final answer
            findings_json_response([]),  # aggregate's final answer
            FakeResponse([text_block("No issues found.")], "end_turn"),  # report's final answer
        ]
    )

    summary = run_scan(tmp_path, client=client, context_optimizer=optimizer)

    assert summary.tokens_before_compression > 0
    assert summary.tokens_after_compression > 0
    assert summary.tokens_after_compression < summary.tokens_before_compression


# ---------------------------------------------------------------------------
# Requirement: a hit budget is reported, not silently exceeded
# ---------------------------------------------------------------------------


def test_scan_mode_stops_cleanly_and_reports_when_budget_is_exceeded(tmp_path) -> None:
    project = sample_repo_with_planted_issues(tmp_path)

    def factory(task_node, tool_registry):
        # Every node's very first call already exceeds the tiny global budget.
        client = FakeClient([FakeResponse([text_block("[]")], "end_turn", input_tokens=10_000, output_tokens=10_000)])
        return Agent(task_node.agent_config, tool_registry, client=client, sleep_fn=lambda _: None)

    summary = run_scan(project, agent_factory=factory, max_cost_usd=0.000001)

    assert summary.status == "BUDGET_EXCEEDED"
    assert summary.report_text == ""


# ---------------------------------------------------------------------------
# discover_files
# ---------------------------------------------------------------------------


def test_discover_files_matches_pattern_and_skips_excluded_dirs(tmp_path) -> None:
    (tmp_path / "a.py").write_text("x = 1\n")
    (tmp_path / "b.py").write_text("x = 2\n")
    (tmp_path / "notes.txt").write_text("hi\n")
    excluded = tmp_path / "__pycache__"
    excluded.mkdir()
    (excluded / "c.py").write_text("x = 3\n")

    files = discover_files(tmp_path)

    names = {f.name for f in files}
    assert names == {"a.py", "b.py"}


def test_discover_files_caps_at_max_files(tmp_path) -> None:
    for i in range(5):
        (tmp_path / f"f{i}.py").write_text("x = 1\n")

    files = discover_files(tmp_path, max_files=3)

    assert len(files) == 3


# ---------------------------------------------------------------------------
# Defensive parsing
# ---------------------------------------------------------------------------


def test_extract_json_array_handles_markdown_fence() -> None:
    text = '```json\n[{"file": "a.py"}]\n```'
    assert _extract_json_array(text) == [{"file": "a.py"}]


def test_extract_json_array_returns_none_for_garbage() -> None:
    assert _extract_json_array("not json at all") is None
    assert _extract_json_array(None) is None


def test_extract_json_array_returns_none_for_non_array_json() -> None:
    assert _extract_json_array('{"not": "an array"}') is None


def test_normalize_finding_falls_back_on_malformed_fields() -> None:
    finding = _normalize_finding(
        {"file": "a.py", "line_range": "not-a-range", "severity": "catastrophic", "description": "x"},
        index=0,
    )
    assert finding is not None
    assert finding.id == "F1"
    assert finding.line_range == [0, 0]
    assert finding.severity == "medium"


def test_normalize_finding_rejects_unusable_entries() -> None:
    assert _normalize_finding({"line_range": [1, 2]}, index=0) is None  # no file
    assert _normalize_finding("not a dict", index=0) is None


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def test_cli_scan_writes_findings_json_and_prints_report(tmp_path, monkeypatch, capsys) -> None:
    from agentmeshai.cli import main

    project = sample_repo_with_planted_issues(tmp_path)
    findings_path = tmp_path / "out.json"

    def fake_run_scan(path, **kwargs):
        return ScanSummary(
            status="COMPLETE",
            files_scanned=["bad_module.py", "secrets.py"],
            findings=[],
            report_text="No issues found.",
            tokens_before_compression=1000,
            tokens_after_compression=200,
        )

    monkeypatch.setattr("agentmeshai.cli.run_scan", fake_run_scan)

    exit_code = main(
        ["scan", str(project), "--findings-json", str(findings_path), "--no-optimize"]
    )

    assert exit_code == 0
    assert json.loads(findings_path.read_text()) == []
    out = capsys.readouterr().out
    assert "Context compression" in out
    assert "80.0%" in out  # (1000-200)/1000
    assert "Status: COMPLETE" in out


def test_cli_scan_returns_nonzero_when_not_complete(monkeypatch) -> None:
    from agentmeshai.cli import main

    def fake_run_scan(path, **kwargs):
        return ScanSummary(
            status="BUDGET_EXCEEDED",
            files_scanned=[],
            findings=[],
            report_text="",
        )

    monkeypatch.setattr("agentmeshai.cli.run_scan", fake_run_scan)

    exit_code = main(["scan", ".", "--findings-json", "/tmp/unused_findings.json"])

    assert exit_code == 1


# ---------------------------------------------------------------------------
# `Finding.status` and `merge_findings` — re-scanning the same report
# ---------------------------------------------------------------------------


def _finding(id, file, description, *, status="open", severity="medium"):
    return Finding(
        id=id,
        file=file,
        line_range=[1, 2],
        severity=severity,
        description=description,
        suggested_fix="fix it",
        status=status,
    )


def test_finding_status_defaults_to_open() -> None:
    finding = Finding(
        id="F1", file="a.py", line_range=[1, 2], severity="low",
        description="x", suggested_fix="y",
    )
    assert finding.status == "open"
    assert finding.to_dict()["status"] == "open"


def test_finding_loads_from_json_without_a_status_field() -> None:
    # A findings.json written before this field existed: Finding(**item)
    # must still work, defaulting to "open" rather than raising.
    from agentmeshai.fix_mode import load_findings

    old_style = [
        {
            "id": "F1", "file": "a.py", "line_range": [1, 2],
            "severity": "low", "description": "x", "suggested_fix": "y",
        }
    ]
    path_findings = json.dumps(old_style)
    import tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as handle:
        handle.write(path_findings)
        path = handle.name
    findings = load_findings(path)
    assert findings[0].status == "open"


def test_merge_findings_keeps_an_unrediscovered_fixed_finding_unchanged() -> None:
    old = [_finding("F1", "a.py", "Hardcoded API key", status="fixed")]
    new: list[Finding] = []  # this scan no longer finds it -- expected, it's fixed

    merged = merge_findings(old, new)

    assert len(merged) == 1
    assert merged[0].id == "F1"
    assert merged[0].status == "fixed"


def test_merge_findings_keeps_an_unrediscovered_open_finding_unchanged() -> None:
    old = [_finding("F1", "a.py", "Hardcoded API key", status="open")]
    new: list[Finding] = []  # a flaky miss this run -- must not silently vanish

    merged = merge_findings(old, new)

    assert len(merged) == 1
    assert merged[0].id == "F1"
    assert merged[0].status == "open"


def test_merge_findings_refreshes_an_open_findings_content_but_keeps_its_id() -> None:
    old = [_finding("F1", "a.py", "Hardcoded API key in auth.py", status="open")]
    new = [_finding("F1", "a.py", "Hardcoded API key found in auth.py", severity="critical")]

    merged = merge_findings(old, new)

    assert len(merged) == 1
    assert merged[0].id == "F1"  # kept, not the new run's own "F1"-by-coincidence
    assert merged[0].status == "open"
    assert merged[0].severity == "critical"  # refreshed from the new run
    assert merged[0].description == "Hardcoded API key found in auth.py"


def test_merge_findings_assigns_the_next_unused_id_to_a_genuinely_new_finding() -> None:
    old = [_finding("F1", "a.py", "Hardcoded API key", status="fixed")]
    new = [_finding("_", "b.py", "Bare except clause")]  # a different file entirely

    merged = merge_findings(old, new)

    assert {f.id for f in merged} == {"F1", "F2"}
    new_one = next(f for f in merged if f.id == "F2")
    assert new_one.status == "open"
    assert new_one.file == "b.py"


def test_merge_findings_reopens_a_fixed_finding_that_recurs() -> None:
    old = [_finding("F3", "auth.py", "Hardcoded API key", status="fixed", severity="critical")]
    new = [_finding("_", "auth.py", "Hardcoded API key found again", severity="critical")]

    merged = merge_findings(old, new)

    assert len(merged) == 1
    assert merged[0].id == "F3"  # same finding recurring, not a new id
    assert merged[0].status == "open"  # the fix didn't stick -- reopened
    assert merged[0].description == "Hardcoded API key found again"


def test_merge_findings_does_not_match_across_different_files() -> None:
    old = [_finding("F1", "a.py", "Hardcoded API key", status="fixed")]
    new = [_finding("_", "b.py", "Hardcoded API key")]  # same wording, different file

    merged = merge_findings(old, new)

    assert len(merged) == 2
    old_one = next(f for f in merged if f.id == "F1")
    assert old_one.status == "fixed"  # untouched -- no match on a different file
    new_one = next(f for f in merged if f.id != "F1")
    assert new_one.status == "open"
    assert new_one.file == "b.py"


def test_findings_to_json_round_trips_through_load_findings(tmp_path) -> None:
    from agentmeshai.fix_mode import load_findings

    findings = [_finding("F1", "a.py", "issue one", status="fixed")]
    path = tmp_path / "findings.json"
    path.write_text(findings_to_json(findings), encoding="utf-8")

    loaded = load_findings(path)
    assert loaded == findings


# ---------------------------------------------------------------------------
# `verify_finding` — a targeted recheck of one finding, for /scan-verify
# ---------------------------------------------------------------------------


def test_extract_json_object_parses_a_verdict() -> None:
    assert _extract_json_object('{"still_present": false, "explanation": "gone"}') == {
        "still_present": False,
        "explanation": "gone",
    }


def test_extract_json_object_returns_none_for_an_array() -> None:
    assert _extract_json_object("[1, 2, 3]") is None


def test_verify_finding_reports_resolved_when_the_model_says_so(tmp_path) -> None:
    finding = _finding("F1", "auth.py", "Hardcoded API key")
    (tmp_path / "auth.py").write_text("API_KEY = os.environ['API_KEY']\n")
    client = FakeClient(
        [
            FakeResponse(
                [text_block('{"still_present": false, "explanation": "Now reads from env."}')],
                "end_turn",
            )
        ]
    )

    still_present, explanation = verify_finding(finding, tmp_path, client=client)

    assert still_present is False
    assert explanation == "Now reads from env."


def test_verify_finding_reports_still_present_when_the_model_says_so(tmp_path) -> None:
    finding = _finding("F1", "auth.py", "Hardcoded API key")
    (tmp_path / "auth.py").write_text("API_KEY = 'sk-hardcoded'\n")
    client = FakeClient(
        [
            FakeResponse(
                [text_block('{"still_present": true, "explanation": "Still hardcoded."}')],
                "end_turn",
            )
        ]
    )

    still_present, explanation = verify_finding(finding, tmp_path, client=client)

    assert still_present is True
    assert explanation == "Still hardcoded."


def test_verify_finding_defaults_to_still_present_on_an_unparseable_answer(tmp_path) -> None:
    finding = _finding("F1", "auth.py", "Hardcoded API key")
    (tmp_path / "auth.py").write_text("API_KEY = os.environ['API_KEY']\n")
    client = FakeClient([FakeResponse([text_block("looks fixed to me")], "end_turn")])

    still_present, explanation = verify_finding(finding, tmp_path, client=client)

    assert still_present is True  # never guessed "fixed" from an unparseable answer
    assert "Could not parse" in explanation


def test_verify_finding_defaults_to_still_present_when_the_run_hits_its_budget(tmp_path) -> None:
    finding = _finding("F1", "auth.py", "Hardcoded API key")
    (tmp_path / "auth.py").write_text("API_KEY = 'sk-hardcoded'\n")
    # One tool call, then a ceiling of 1 step -- the run cannot take the
    # second step needed to answer, so it ends BUDGET_EXCEEDED rather than
    # ever reaching a verdict.
    client = FakeClient(
        [FakeResponse([tool_use_block("tu_1", "read_file", {"path": "auth.py"})], "tool_use")]
    )

    still_present, explanation = verify_finding(finding, tmp_path, client=client, max_steps=1)

    assert still_present is True
    assert "before reaching a verdict" in explanation
