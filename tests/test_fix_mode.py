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
import subprocess
import sys
from pathlib import Path

import pytest

from agentmeshai.cli import format_fix_summary, main
from agentmeshai.fix_mode import (
    FixResult,
    FixSummary,
    PendingPatch,
    PullRequestOutcome,
    fix_finding,
    load_findings,
    run_fix,
)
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


# ---------------------------------------------------------------------------
# --open-pr: one branch/commit/push/PR for the whole run, after every
# finding is done. Real git repos and a real local bare "origin" remote
# throughout (no mocking git itself) -- only `gh` is faked, since it
# isn't installed in this environment and would need real GitHub auth.
# ---------------------------------------------------------------------------


def _git(*args: str, cwd: Path) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True)


@pytest.fixture
def git_project(tmp_path: Path) -> Path:
    """A real git repository with one commit already on `main`."""
    _git("init", "-b", "main", "-q", cwd=tmp_path)
    _git("config", "user.email", "test@example.com", cwd=tmp_path)
    _git("config", "user.name", "Test", cwd=tmp_path)
    (tmp_path / "README.md").write_text("hello\n")
    _git("add", "README.md", cwd=tmp_path)
    _git("commit", "-q", "-m", "initial commit", cwd=tmp_path)
    return tmp_path


@pytest.fixture
def git_project_with_remote(git_project: Path, tmp_path_factory) -> Path:
    """`git_project`, with a real local bare repository as its 'origin'
    remote -- `git_push` in these tests pushes there for real."""
    bare = tmp_path_factory.mktemp("bare") / "origin.git"
    _git("init", "--bare", "-q", str(bare), cwd=git_project)
    _git("remote", "add", "origin", str(bare), cwd=git_project)
    return git_project


@pytest.fixture
def open_pr_ready(git_project_with_remote: Path, monkeypatch) -> Path:
    """A repo where `--open-pr`'s preflight passes: `gh` "installed", a
    "GitHub" remote (both faked -- this suite isn't re-testing
    `GitTools.pr_tool_available`'s own detection, already covered by
    tests/test_git.py), and a real local bare repo `git_push` actually
    pushes to.
    """
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/gh" if name == "gh" else None)
    monkeypatch.setattr("agentmeshai.tools.git.GitTools._has_github_remote", lambda self: True)
    return git_project_with_remote


def _fake_gh_pr_create(pr_url: str = "https://github.com/example/repo/pull/1"):
    """A `subprocess.run` stand-in for `agentmeshai.tools.git.subprocess.run`
    that fakes only `gh` invocations -- every real `git ...` call (status,
    add, commit, push) still goes through the genuine `subprocess.run`,
    since `_finish_open_pr` needs those to actually happen for real.
    """
    real_run = subprocess.run

    def fake_run(args, **kwargs):
        if args and args[0] == "gh":
            return subprocess.CompletedProcess(args, 0, stdout=pr_url + "\n", stderr="")
        return real_run(args, **kwargs)

    return fake_run


def _commit_calc_py(project: Path) -> None:
    (project / "calc.py").write_text(BEFORE)
    _git("add", "calc.py", cwd=project)
    _git("commit", "-q", "-m", "add calc.py", cwd=project)


def _one_finding_client() -> FakeClient:
    return FakeClient(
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
            FakeResponse([text_block("done")], "end_turn"),
        ]
    )


def test_run_fix_open_pr_creates_branch_commits_pushes_and_opens_pr(
    open_pr_ready, monkeypatch
) -> None:
    _commit_calc_py(open_pr_ready)
    monkeypatch.setattr("agentmeshai.tools.git.subprocess.run", _fake_gh_pr_create())
    pr_calls = []

    summary = run_fix(
        [make_finding()],
        open_pr_ready,
        client=_one_finding_client(),
        approve_fn=lambda f, p: True,
        open_pr=True,
        pr_approve_fn=lambda pending: (pr_calls.append(pending), True)[1],
    )

    assert len(summary.fixed) == 1
    outcome = summary.pull_request
    assert outcome.approved is True
    assert outcome.pushed is True
    assert outcome.pr_url == "https://github.com/example/repo/pull/1"
    assert outcome.error is None
    assert len(pr_calls) == 1
    assert pr_calls[0].files == ["calc.py"]
    assert pr_calls[0].branch == outcome.branch

    # Back on the original branch...
    status_lines = _git(
        "status", "--porcelain=v1", "--branch", cwd=open_pr_ready
    ).stdout.splitlines()
    assert status_lines[0].startswith("## main")
    # ...and the fix genuinely reached the remote, on the new branch.
    _git("fetch", "origin", outcome.branch, cwd=open_pr_ready)
    pushed_content = _git(
        "show", f"origin/{outcome.branch}:calc.py", cwd=open_pr_ready
    ).stdout
    assert pushed_content == AFTER
    commit_subject = _git(
        "log", "-1", "--pretty=%s", f"origin/{outcome.branch}", cwd=open_pr_ready
    ).stdout.strip()
    assert commit_subject == "Fix 1 issue found by compy scan"


def test_run_fix_open_pr_denial_leaves_fix_uncommitted_on_branch(open_pr_ready) -> None:
    _commit_calc_py(open_pr_ready)

    summary = run_fix(
        [make_finding()],
        open_pr_ready,
        client=_one_finding_client(),
        approve_fn=lambda f, p: True,
        open_pr=True,
        pr_approve_fn=lambda pending: False,
    )

    assert len(summary.fixed) == 1
    outcome = summary.pull_request
    assert outcome.approved is False
    assert outcome.pushed is False
    assert outcome.pr_url is None

    # Nothing discarded: still parked on the new branch, fix present but
    # uncommitted, nothing pushed anywhere.
    status_lines = _git(
        "status", "--porcelain=v1", "--branch", cwd=open_pr_ready
    ).stdout.splitlines()
    assert status_lines[0].startswith(f"## {outcome.branch}")
    assert any("calc.py" in line for line in status_lines[1:])
    assert (open_pr_ready / "calc.py").read_text() == AFTER
    fetch = _git("fetch", "origin", outcome.branch, cwd=open_pr_ready)
    assert fetch.returncode != 0  # nothing to fetch -- never pushed


def test_run_fix_open_pr_nothing_fixed_switches_back_without_asking(open_pr_ready) -> None:
    _commit_calc_py(open_pr_ready)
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
        ]
    )
    pr_approve_calls = []

    summary = run_fix(
        [make_finding()],
        open_pr_ready,
        client=client,
        approve_fn=lambda f, p: False,  # reject the patch itself
        open_pr=True,
        pr_approve_fn=lambda pending: (pr_approve_calls.append(pending), True)[1],
    )

    assert len(summary.skipped) == 1
    outcome = summary.pull_request
    assert outcome.approved is None
    assert "Nothing was fixed" in outcome.error
    assert pr_approve_calls == []  # never even asked

    status_lines = _git(
        "status", "--porcelain=v1", "--branch", cwd=open_pr_ready
    ).stdout.splitlines()
    assert status_lines[0].startswith("## main")


def test_run_fix_open_pr_requires_pr_approve_fn(open_pr_ready) -> None:
    with pytest.raises(ValueError, match="pr_approve_fn"):
        run_fix(
            [make_finding()],
            open_pr_ready,
            client=FakeClient([]),
            approve_fn=lambda f, p: True,
            open_pr=True,
        )


def test_run_fix_open_pr_requires_a_git_repo(tmp_path) -> None:
    with pytest.raises(ValueError, match="git repository"):
        run_fix(
            [make_finding()],
            tmp_path,
            client=FakeClient([]),
            approve_fn=lambda f, p: True,
            open_pr=True,
            pr_approve_fn=lambda pending: True,
        )


def test_run_fix_open_pr_requires_gh_and_github_remote(git_project) -> None:
    with pytest.raises(ValueError, match="gh"):
        run_fix(
            [make_finding()],
            git_project,
            client=FakeClient([]),
            approve_fn=lambda f, p: True,
            open_pr=True,
            pr_approve_fn=lambda pending: True,
        )


def test_run_fix_open_pr_requires_a_clean_working_tree(open_pr_ready) -> None:
    (open_pr_ready / "dirty.txt").write_text("uncommitted\n")
    _git("add", "dirty.txt", cwd=open_pr_ready)

    with pytest.raises(ValueError, match="clean working tree"):
        run_fix(
            [make_finding()],
            open_pr_ready,
            client=FakeClient([]),
            approve_fn=lambda f, p: True,
            open_pr=True,
            pr_approve_fn=lambda pending: True,
        )


def test_fix_finding_open_pr_does_not_register_mutating_git_tools(git_project) -> None:
    from agentmeshai.registry import ToolRegistry
    from agentmeshai.tools import register_default_tools

    registry = ToolRegistry()
    register_default_tools(registry, git_project, git_mutating=False)

    names = {schema["name"] for schema in registry.to_anthropic_tools()}
    assert {"git_status", "git_diff", "git_log"} <= names
    assert not ({"git_add", "git_commit", "git_branch", "git_push"} & names)


def test_fix_finding_threads_open_pr_into_git_mutating(monkeypatch, tmp_path) -> None:
    import agentmeshai.fix_mode as fix_mode_module

    (tmp_path / "calc.py").write_text(BEFORE)
    captured = {}
    original = fix_mode_module.register_default_tools

    def spy(registry, project_root, **kwargs):
        captured.update(kwargs)
        return original(registry, project_root, **kwargs)

    monkeypatch.setattr("agentmeshai.fix_mode.register_default_tools", spy)

    client = FakeClient([FakeResponse([text_block("not worth fixing")], "end_turn")])
    fix_finding(make_finding(), tmp_path, client=client, approve_fn=lambda f, p: True, open_pr=True)

    assert captured["git_mutating"] is False


def test_format_fix_summary_reports_pull_request_outcome() -> None:
    summary = FixSummary(
        results=[FixResult(finding_id="F1", outcome="fixed", detail="ok", approved=True)],
        pull_request=PullRequestOutcome(
            branch="compy-fix-1",
            approved=True,
            pushed=True,
            pr_url="https://github.com/x/y/pull/2",
        ),
    )

    assert "https://github.com/x/y/pull/2" in format_fix_summary(summary)


def test_cli_fix_open_pr_flag_reaches_run_fix(tmp_path, monkeypatch) -> None:
    findings_path = tmp_path / "findings.json"
    findings_path.write_text(json.dumps([make_finding().to_dict()]))
    captured = {}

    def fake_run_fix(findings, project_root, **kwargs):
        captured.update(kwargs)
        return FixSummary(results=[])

    monkeypatch.setattr("agentmeshai.cli.run_fix", fake_run_fix)

    exit_code = main(
        [
            "fix",
            "F1",
            "--findings-json",
            str(findings_path),
            "--project-root",
            str(tmp_path),
            "--yes",
            "--open-pr",
        ]
    )

    assert exit_code == 0
    assert captured["open_pr"] is True
    assert captured["pr_approve_fn"] is not None


def test_cli_fix_without_open_pr_passes_false_and_none(tmp_path, monkeypatch) -> None:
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
        ]
    )

    assert captured["open_pr"] is False
    assert captured["pr_approve_fn"] is None


def test_cli_fix_open_pr_preflight_error_is_reported_cleanly(tmp_path, monkeypatch) -> None:
    findings_path = tmp_path / "findings.json"
    findings_path.write_text(json.dumps([make_finding().to_dict()]))

    def fake_run_fix(findings, project_root, **kwargs):
        raise ValueError("open_pr=True requires project_root to be a git repository.")

    monkeypatch.setattr("agentmeshai.cli.run_fix", fake_run_fix)

    exit_code = main(
        [
            "fix",
            "F1",
            "--findings-json",
            str(findings_path),
            "--project-root",
            str(tmp_path),
            "--yes",
            "--open-pr",
        ]
    )

    assert exit_code == 2


# ---------------------------------------------------------------------------
# Project memory (COMPY.md)
# ---------------------------------------------------------------------------


def test_fix_finding_injects_compy_md_into_the_system_prompt(tmp_path) -> None:
    (tmp_path / "calc.py").write_text(BEFORE)
    (tmp_path / "COMPY.md").write_text("This file uses tabs, not spaces.")
    client = FakeClient([FakeResponse([text_block("not fixing this")], "end_turn")])

    fix_finding(make_finding(), tmp_path, client=client, approve_fn=lambda f, p: True)

    system_prompt = client.messages.calls[0]["system"]
    assert "This file uses tabs, not spaces." in system_prompt
    assert "Project memory (COMPY.md)" in system_prompt
