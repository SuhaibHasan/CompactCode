"""End-to-end tests for fix mode (Step 6): `fix_finding`/`run_fix` and the
`compy fix` CLI.

The build sequence's own spec: load a finding, simulate approval, confirm
the file was patched and tests re-run; then simulate rejection and
confirm the file was untouched. No real API call — a fake client cans
the model's turns, and `approve_fn` is a plain Python callback rather
than real stdin, exactly the seam this module is built around.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from agentmeshai.cli import format_fix_summary, main
from agentmeshai.fix_mode import FixSummary, PendingPatch, fix_finding, load_findings, run_fix
from agentmeshai.scan_mode import Finding
from tests.test_agent import FakeClient, FakeResponse, text_block, tool_use_block
from tests.test_tools import make_diff

BEFORE = "def add(a, b):\n    return a + b\n"
AFTER = 'def add(a, b):\n    """Return the sum of a and b."""\n    return a + b\n'


def make_finding(file: str = "calc.py") -> Finding:
    return Finding(
        id="F1",
        file=file,
        line_range=[1, 1],
        severity="low",
        description="Missing docstring on add().",
        suggested_fix="Add a one-line docstring.",
    )


def verify_cmd() -> str:
    return f'{sys.executable} -c "import calc; assert calc.add(1, 2) == 3"'


# ---------------------------------------------------------------------------
# The build sequence's own two scenarios
# ---------------------------------------------------------------------------


def test_fix_mode_approval_applies_patch_and_reruns_tests(tmp_path) -> None:
    (tmp_path / "calc.py").write_text(BEFORE)
    finding = make_finding()

    client = FakeClient(
        [
            FakeResponse([tool_use_block("tu_1", "read_file", {"path": "calc.py"})], "tool_use"),
            FakeResponse(
                [
                    text_block("I'll add a short docstring explaining what add() returns."),
                    tool_use_block(
                        "tu_2",
                        "apply_patch",
                        {"path": "calc.py", "diff": make_diff("calc.py", BEFORE, AFTER)},
                    ),
                ],
                "tool_use",
            ),
            FakeResponse([tool_use_block("tu_3", "run_command", {"cmd": verify_cmd()})], "tool_use"),
            FakeResponse([text_block("Added the docstring; verification passed.")], "end_turn"),
        ]
    )

    seen_prompts = []

    def approve_fn(finding, pending):
        seen_prompts.append(pending)
        return True

    result = fix_finding(finding, tmp_path, client=client, approve_fn=approve_fn)

    # The file was actually patched correctly.
    assert (tmp_path / "calc.py").read_text() == AFTER

    assert result.outcome == "fixed"
    assert result.approved is True
    assert result.finding_id == "F1"

    # The human was shown the real diff and the model's own reasoning
    # before approving — not a parallel confirmation mechanism.
    assert len(seen_prompts) == 1
    assert "def add" in seen_prompts[0].diff
    assert seen_prompts[0].path == "calc.py"
    assert "docstring" in seen_prompts[0].reasoning.lower()


def test_fix_mode_rejection_leaves_file_untouched(tmp_path) -> None:
    (tmp_path / "calc.py").write_text(BEFORE)
    finding = make_finding()

    client = FakeClient(
        [
            FakeResponse([tool_use_block("tu_1", "read_file", {"path": "calc.py"})], "tool_use"),
            FakeResponse(
                [
                    tool_use_block(
                        "tu_2",
                        "apply_patch",
                        {"path": "calc.py", "diff": make_diff("calc.py", BEFORE, AFTER)},
                    )
                ],
                "tool_use",
            ),
            FakeResponse([text_block("Understood, I will not make this change.")], "end_turn"),
        ]
    )

    result = fix_finding(finding, tmp_path, client=client, approve_fn=lambda finding, pending: False)

    # Nothing was modified.
    assert (tmp_path / "calc.py").read_text() == BEFORE
    assert result.outcome == "skipped"
    assert result.approved is False
    assert result.diff is not None  # still shown what would have applied


# ---------------------------------------------------------------------------
# Requirement 5: fixed vs. skipped vs. failed (patch conflict / test failure)
# ---------------------------------------------------------------------------


def test_fix_mode_patch_conflict_is_reported_as_failed(tmp_path) -> None:
    (tmp_path / "calc.py").write_text(BEFORE)
    finding = make_finding()

    # No read_file first: apply_patch has no baseline hash, so it raises
    # PatchConflictError rather than guessing.
    client = FakeClient(
        [
            FakeResponse(
                [
                    tool_use_block(
                        "tu_1",
                        "apply_patch",
                        {"path": "calc.py", "diff": make_diff("calc.py", BEFORE, AFTER)},
                    )
                ],
                "tool_use",
            ),
            FakeResponse([text_block("Hmm, that failed.")], "end_turn"),
        ]
    )

    result = fix_finding(finding, tmp_path, client=client, approve_fn=lambda f, p: True)

    assert result.outcome == "failed"
    assert "Patch conflict" in result.detail
    assert (tmp_path / "calc.py").read_text() == BEFORE


def test_fix_mode_test_failure_after_fix_is_reported_as_failed(tmp_path) -> None:
    (tmp_path / "calc.py").write_text(BEFORE)
    finding = make_finding()

    failing_cmd = f'{sys.executable} -c "import sys; sys.exit(1)"'
    client = FakeClient(
        [
            FakeResponse([tool_use_block("tu_1", "read_file", {"path": "calc.py"})], "tool_use"),
            FakeResponse(
                [
                    tool_use_block(
                        "tu_2",
                        "apply_patch",
                        {"path": "calc.py", "diff": make_diff("calc.py", BEFORE, AFTER)},
                    )
                ],
                "tool_use",
            ),
            FakeResponse([tool_use_block("tu_3", "run_command", {"cmd": failing_cmd})], "tool_use"),
            FakeResponse([text_block("Verification failed unexpectedly.")], "end_turn"),
        ]
    )

    result = fix_finding(finding, tmp_path, client=client, approve_fn=lambda f, p: True)

    assert result.outcome == "failed"
    assert "Test" in result.detail
    # The patch was still applied — only the post-fix test failed.
    assert (tmp_path / "calc.py").read_text() == AFTER


def test_fix_mode_no_patch_proposed_is_reported_as_failed(tmp_path) -> None:
    (tmp_path / "calc.py").write_text(BEFORE)
    finding = make_finding()

    client = FakeClient([FakeResponse([text_block("This isn't actually a bug.")], "end_turn")])

    result = fix_finding(finding, tmp_path, client=client, approve_fn=lambda f, p: True)

    assert result.outcome == "failed"
    assert result.approved is None
    assert (tmp_path / "calc.py").read_text() == BEFORE


# ---------------------------------------------------------------------------
# run_fix over multiple findings
# ---------------------------------------------------------------------------


def test_run_fix_processes_each_finding_independently_in_order(tmp_path) -> None:
    (tmp_path / "a.py").write_text(BEFORE)
    (tmp_path / "b.py").write_text(BEFORE)
    findings = [make_finding("a.py"), Finding(**{**make_finding("b.py").to_dict(), "id": "F2"})]

    client = FakeClient(
        [
            # F1 (a.py)
            FakeResponse([tool_use_block("tu_1", "read_file", {"path": "a.py"})], "tool_use"),
            FakeResponse(
                [tool_use_block("tu_2", "apply_patch", {"path": "a.py", "diff": make_diff("a.py", BEFORE, AFTER)})],
                "tool_use",
            ),
            FakeResponse([text_block("done")], "end_turn"),
            # F2 (b.py)
            FakeResponse([tool_use_block("tu_1", "read_file", {"path": "b.py"})], "tool_use"),
            FakeResponse(
                [tool_use_block("tu_2", "apply_patch", {"path": "b.py", "diff": make_diff("b.py", BEFORE, AFTER)})],
                "tool_use",
            ),
            FakeResponse([text_block("done")], "end_turn"),
        ]
    )

    summary = run_fix(findings, tmp_path, client=client, approve_fn=lambda f, p: True)

    assert len(summary.fixed) == 2
    assert len(summary.skipped) == 0
    assert len(summary.failed) == 0
    assert (tmp_path / "a.py").read_text() == AFTER
    assert (tmp_path / "b.py").read_text() == AFTER


# ---------------------------------------------------------------------------
# load_findings
# ---------------------------------------------------------------------------


def test_load_findings_round_trips_with_scan_mode_output(tmp_path) -> None:
    findings = [make_finding("a.py"), Finding(**{**make_finding("b.py").to_dict(), "id": "F2"})]
    path = tmp_path / "findings.json"
    path.write_text(json.dumps([f.to_dict() for f in findings], indent=2))

    loaded = load_findings(path)

    assert [f.id for f in loaded] == ["F1", "F2"]
    assert loaded[0].file == "a.py"


# ---------------------------------------------------------------------------
# format_fix_summary
# ---------------------------------------------------------------------------


def test_format_fix_summary_reports_counts_and_details() -> None:
    from agentmeshai.fix_mode import FixResult

    summary = FixSummary(
        results=[
            FixResult(finding_id="F1", outcome="fixed", detail="Patch applied.", approved=True),
            FixResult(finding_id="F2", outcome="skipped", detail="Rejected.", approved=False),
            FixResult(finding_id="F3", outcome="failed", detail="Patch conflict: x", approved=True),
        ]
    )
    rendered = format_fix_summary(summary)
    assert "Fixed: 1, Skipped: 1, Failed: 1" in rendered
    assert "[FIXED] F1: Patch applied." in rendered
    assert "[SKIPPED] F2: Rejected." in rendered
    assert "[FAILED] F3: Patch conflict: x" in rendered


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def test_cli_fix_single_finding_by_id(tmp_path, monkeypatch) -> None:
    findings_path = tmp_path / "findings.json"
    findings_path.write_text(json.dumps([make_finding().to_dict()]))
    captured = {}

    def fake_run_fix(findings, project_root, **kwargs):
        captured["findings"] = findings
        captured["project_root"] = project_root
        captured.update(kwargs)
        return FixSummary(results=[])

    monkeypatch.setattr("agentmeshai.cli.run_fix", fake_run_fix)

    exit_code = main(
        ["fix", "F1", "--findings-json", str(findings_path), "--project-root", str(tmp_path), "--yes"]
    )

    assert exit_code == 0
    assert [f.id for f in captured["findings"]] == ["F1"]
    # --yes builds a callback that auto-approves apply_patch specifically.
    pending = PendingPatch(tool_use_id="tu_1", tool_name="apply_patch", params={}, reasoning="")
    assert captured["approve_fn"](make_finding(), pending) is True
    assert captured["confine_command_paths"] is False  # off unless asked for
    assert captured["mcp_toolset"] is None  # off unless asked for


def test_cli_confine_command_paths_flag_reaches_run_fix(tmp_path, monkeypatch) -> None:
    findings_path = tmp_path / "findings.json"
    findings_path.write_text(json.dumps([make_finding().to_dict()]))
    captured = {}

    def fake_run_fix(findings, project_root, **kwargs):
        captured.update(kwargs)
        return FixSummary(results=[])

    monkeypatch.setattr("agentmeshai.cli.run_fix", fake_run_fix)

    main(
        [
            "fix",
            "F1",
            "--findings-json",
            str(findings_path),
            "--project-root",
            str(tmp_path),
            "--yes",
            "--confine-command-paths",
        ]
    )

    assert captured["confine_command_paths"] is True


def test_cli_fix_unknown_finding_id_errors(tmp_path) -> None:
    findings_path = tmp_path / "findings.json"
    findings_path.write_text(json.dumps([make_finding().to_dict()]))

    exit_code = main(["fix", "NOPE", "--findings-json", str(findings_path)])

    assert exit_code == 2


def test_cli_fix_all_restricts_by_file(tmp_path, monkeypatch) -> None:
    findings_path = tmp_path / "findings.json"
    findings_path.write_text(
        json.dumps(
            [
                make_finding("a.py").to_dict(),
                {**make_finding("b.py").to_dict(), "id": "F2"},
            ]
        )
    )
    captured = {}

    def fake_run_fix(findings, project_root, **kwargs):
        captured["findings"] = findings
        return FixSummary(results=[])

    monkeypatch.setattr("agentmeshai.cli.run_fix", fake_run_fix)

    main(["fix", "--all", "--file", "a.py", "--findings-json", str(findings_path)])

    assert [f.file for f in captured["findings"]] == ["a.py"]


def test_cli_fix_all_without_file_selects_everything(tmp_path, monkeypatch) -> None:
    findings_path = tmp_path / "findings.json"
    findings_path.write_text(
        json.dumps(
            [
                make_finding("a.py").to_dict(),
                {**make_finding("b.py").to_dict(), "id": "F2"},
            ]
        )
    )
    captured = {}

    def fake_run_fix(findings, project_root, **kwargs):
        captured["findings"] = findings
        return FixSummary(results=[])

    monkeypatch.setattr("agentmeshai.cli.run_fix", fake_run_fix)

    main(["fix", "--all", "--findings-json", str(findings_path)])

    assert len(captured["findings"]) == 2


def test_cli_fix_requires_a_target(tmp_path) -> None:
    findings_path = tmp_path / "findings.json"
    findings_path.write_text(json.dumps([make_finding().to_dict()]))

    exit_code = main(["fix", "--findings-json", str(findings_path)])

    assert exit_code == 2


def test_cli_fix_returns_nonzero_when_anything_failed(monkeypatch, tmp_path) -> None:
    from agentmeshai.fix_mode import FixResult

    findings_path = tmp_path / "findings.json"
    findings_path.write_text(json.dumps([make_finding().to_dict()]))

    def fake_run_fix(findings, project_root, **kwargs):
        return FixSummary(
            results=[FixResult(finding_id="F1", outcome="failed", detail="x", approved=True)]
        )

    monkeypatch.setattr("agentmeshai.cli.run_fix", fake_run_fix)

    exit_code = main(["fix", "F1", "--findings-json", str(findings_path), "--yes"])

    assert exit_code == 1
