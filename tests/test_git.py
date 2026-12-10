"""Tests for the git tools (agentmeshai.tools.git).

Every test here runs against a real git repository under a temporary
directory (`git init`, a fixed initial branch name, and a fake identity
so commits don't fail for lack of one) — no mocking of git itself, the
same reason tests/test_tools.py exercises the file-editing tools against
a real filesystem. Only `open_pull_request`'s "gh is available" path is
faked, since `gh` isn't installed in this environment and would need
real GitHub auth/network regardless.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from agentmeshai.registry import ToolRegistry
from agentmeshai.tools.git import GitTools, is_git_repo, register_git_tools


def _run(*args: str, cwd: Path) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A real, empty (no commits yet) git repository."""
    _run("init", "-b", "main", "-q", cwd=tmp_path)
    _run("config", "user.email", "test@example.com", cwd=tmp_path)
    _run("config", "user.name", "Test", cwd=tmp_path)
    return tmp_path


def _commit_a_file(repo: Path, name: str = "f.txt", content: str = "hello\n") -> None:
    (repo / name).write_text(content)
    _run("add", name, cwd=repo)
    _run("commit", "-q", "-m", f"add {name}", cwd=repo)


# ---------------------------------------------------------------------------
# is_git_repo / registration
# ---------------------------------------------------------------------------


def test_is_git_repo_true_for_a_real_repo(repo: Path) -> None:
    assert is_git_repo(repo) is True


def test_is_git_repo_false_for_a_plain_directory(tmp_path: Path) -> None:
    assert is_git_repo(tmp_path) is False


def test_register_git_tools_returns_none_for_a_non_repo(tmp_path: Path) -> None:
    registry = ToolRegistry()
    result = register_git_tools(registry, tmp_path)

    assert result is None
    names = {schema["name"] for schema in registry.to_anthropic_tools()}
    assert not any(name.startswith("git_") for name in names)


def test_register_git_tools_registers_the_read_write_set_without_gh(repo: Path) -> None:
    registry = ToolRegistry()
    tools = register_git_tools(registry, repo)

    assert tools is not None
    names = {schema["name"] for schema in registry.to_anthropic_tools()}
    assert names == {
        "git_status",
        "git_diff",
        "git_log",
        "git_add",
        "git_commit",
        "git_branch",
        "git_push",
    }
    assert "open_pull_request" not in names  # gh isn't installed here
    assert tools.gated_tool_names == ["git_push"]


# ---------------------------------------------------------------------------
# git_status
# ---------------------------------------------------------------------------


def test_git_status_on_a_fresh_repo_with_no_commits(repo: Path) -> None:
    tools = GitTools(repo)

    result = tools.git_status()

    assert result["success"] is True
    assert result["branch"] == "main"
    assert result["clean"] is True
    assert result["staged"] == result["unstaged"] == result["untracked"] == []


def test_git_status_reports_untracked_files(repo: Path) -> None:
    (repo / "new.txt").write_text("hi\n")
    tools = GitTools(repo)

    result = tools.git_status()

    assert result["untracked"] == ["new.txt"]
    assert result["clean"] is False


def test_git_status_reports_staged_and_unstaged_separately(repo: Path) -> None:
    _commit_a_file(repo, "tracked.txt", "v1\n")
    (repo / "tracked.txt").write_text("v2\n")
    (repo / "another.txt").write_text("new\n")
    tools = GitTools(repo)
    tools.git_add(["another.txt"])

    result = tools.git_status()

    assert result["staged"] == ["another.txt"]
    assert result["unstaged"] == ["tracked.txt"]
    assert result["untracked"] == []


def test_git_status_after_a_commit_reports_the_branch_name(repo: Path) -> None:
    _commit_a_file(repo)
    tools = GitTools(repo)

    result = tools.git_status()

    assert result["branch"] == "main"
    assert result["clean"] is True


def test_git_status_reports_detached_head_as_head(repo: Path) -> None:
    _commit_a_file(repo)
    _run("checkout", "-q", "--detach", cwd=repo)
    tools = GitTools(repo)

    result = tools.git_status()

    assert result["branch"] == "HEAD"


# ---------------------------------------------------------------------------
# git_add / git_commit
# ---------------------------------------------------------------------------


def test_git_add_requires_at_least_one_path(repo: Path) -> None:
    tools = GitTools(repo)

    with pytest.raises(ValueError):
        tools.git_add([])


def test_git_add_stages_the_given_files(repo: Path) -> None:
    (repo / "a.txt").write_text("a\n")
    (repo / "b.txt").write_text("b\n")
    tools = GitTools(repo)

    result = tools.git_add(["a.txt"])

    assert result == {"success": True, "staged": ["a.txt"]}
    status = tools.git_status()
    assert status["staged"] == ["a.txt"]
    assert status["untracked"] == ["b.txt"]  # b.txt was never staged


def test_git_commit_requires_a_non_empty_message(repo: Path) -> None:
    tools = GitTools(repo)

    with pytest.raises(ValueError):
        tools.git_commit("   ")


def test_git_commit_fails_cleanly_when_nothing_is_staged(repo: Path) -> None:
    tools = GitTools(repo)

    result = tools.git_commit("nothing to commit")

    assert result["success"] is False
    assert "nothing is staged" in result["error"].lower()


def test_git_commit_never_stages_anything_itself(repo: Path) -> None:
    (repo / "untracked.txt").write_text("x\n")
    tools = GitTools(repo)

    result = tools.git_commit("should fail")

    assert result["success"] is False


def test_git_commit_commits_staged_changes_and_returns_a_hash(repo: Path) -> None:
    (repo / "a.txt").write_text("a\n")
    tools = GitTools(repo)
    tools.git_add(["a.txt"])

    result = tools.git_commit("add a.txt")

    assert result["success"] is True
    assert result["message"] == "add a.txt"
    assert len(result["hash"]) == 40  # a real, full commit sha

    log = tools.git_log()
    assert log["commits"][0]["hash"] == result["hash"]
    assert log["commits"][0]["message"] == "add a.txt"


# ---------------------------------------------------------------------------
# git_diff
# ---------------------------------------------------------------------------


def test_git_diff_shows_unstaged_changes(repo: Path) -> None:
    _commit_a_file(repo, "f.txt", "v1\n")
    (repo / "f.txt").write_text("v2\n")
    tools = GitTools(repo)

    result = tools.git_diff()

    assert result["success"] is True
    assert "-v1" in result["diff"]
    assert "+v2" in result["diff"]
    assert result["truncated"] is False


def test_git_diff_staged_shows_only_staged_changes(repo: Path) -> None:
    _commit_a_file(repo, "f.txt", "v1\n")
    (repo / "f.txt").write_text("v2\n")
    (repo / "g.txt").write_text("new\n")
    tools = GitTools(repo)
    tools.git_add(["f.txt"])

    staged_diff = tools.git_diff(staged=True)
    unstaged_diff = tools.git_diff(staged=False)

    assert "+v2" in staged_diff["diff"]
    assert "new" not in staged_diff["diff"]  # g.txt was never staged
    assert unstaged_diff["diff"] == ""  # f.txt's only change is staged


def test_git_diff_restricts_to_one_path(repo: Path) -> None:
    _commit_a_file(repo, "f.txt", "v1\n")
    _commit_a_file(repo, "g.txt", "v1\n")
    (repo / "f.txt").write_text("v2\n")
    (repo / "g.txt").write_text("v2\n")
    tools = GitTools(repo)

    result = tools.git_diff(path="f.txt")

    assert "f.txt" in result["diff"]
    assert "g.txt" not in result["diff"]


def test_git_diff_truncates_a_large_diff(repo: Path) -> None:
    _commit_a_file(repo, "f.txt", "v1\n")
    (repo / "f.txt").write_text("x" * 5000 + "\n")
    tools = GitTools(repo, max_output_chars=100)

    result = tools.git_diff()

    assert result["truncated"] is True
    assert "truncated" in result["diff"]
    assert len(result["diff"]) < 5000


# ---------------------------------------------------------------------------
# git_log
# ---------------------------------------------------------------------------


def test_git_log_on_a_fresh_repo_returns_no_commits(repo: Path) -> None:
    tools = GitTools(repo)

    result = tools.git_log()

    assert result == {"success": True, "commits": []}


def test_git_log_returns_recent_commits_newest_first(repo: Path) -> None:
    _commit_a_file(repo, "a.txt")
    _commit_a_file(repo, "b.txt")
    tools = GitTools(repo)

    result = tools.git_log()

    assert result["success"] is True
    messages = [c["message"] for c in result["commits"]]
    assert messages == ["add b.txt", "add a.txt"]
    assert all(len(c["hash"]) == 40 for c in result["commits"])


def test_git_log_respects_max_count(repo: Path) -> None:
    for name in ("a.txt", "b.txt", "c.txt"):
        _commit_a_file(repo, name)
    tools = GitTools(repo)

    result = tools.git_log(max_count=2)

    assert len(result["commits"]) == 2


# ---------------------------------------------------------------------------
# git_branch
# ---------------------------------------------------------------------------


def test_git_branch_requires_a_non_empty_name(repo: Path) -> None:
    tools = GitTools(repo)

    with pytest.raises(ValueError):
        tools.git_branch("  ")


def test_git_branch_creates_and_switches(repo: Path) -> None:
    _commit_a_file(repo)
    tools = GitTools(repo)

    result = tools.git_branch("feature/x")

    assert result == {"success": True, "branch": "feature/x", "created": True}
    assert tools.git_status()["branch"] == "feature/x"


def test_git_branch_switches_to_an_existing_branch_without_create(repo: Path) -> None:
    _commit_a_file(repo)
    tools = GitTools(repo)
    tools.git_branch("feature/x")
    tools.git_branch("main", create=False)

    result = tools.git_branch("feature/x", create=False)

    assert result["success"] is True
    assert tools.git_status()["branch"] == "feature/x"


def test_git_branch_reports_failure_for_a_bad_switch(repo: Path) -> None:
    tools = GitTools(repo)

    result = tools.git_branch("does-not-exist", create=False)

    assert result["success"] is False
    assert result["error"]


# ---------------------------------------------------------------------------
# git_push -- against a real local bare "remote," fully offline
# ---------------------------------------------------------------------------


@pytest.fixture
def repo_with_remote(repo: Path, tmp_path_factory) -> Path:
    """`repo`, with a local bare repository set as its 'origin' remote —
    a real push target, no network involved."""
    bare = tmp_path_factory.mktemp("bare") / "origin.git"
    _run("init", "--bare", "-q", str(bare), cwd=repo)
    _run("remote", "add", "origin", str(bare), cwd=repo)
    _commit_a_file(repo)
    return repo


def test_git_push_pushes_the_current_branch_by_default(repo_with_remote: Path) -> None:
    tools = GitTools(repo_with_remote)

    result = tools.git_push()

    assert result["success"] is True
    assert result["remote"] == "origin"
    assert result["branch"] == "main"


def test_git_push_a_specific_branch(repo_with_remote: Path) -> None:
    tools = GitTools(repo_with_remote)
    tools.git_branch("feature/y")
    _commit_a_file(repo_with_remote, "y.txt")

    result = tools.git_push(branch="feature/y")

    assert result["success"] is True
    assert result["branch"] == "feature/y"


def test_git_push_reports_failure_for_an_unknown_remote(repo_with_remote: Path) -> None:
    tools = GitTools(repo_with_remote)

    result = tools.git_push(remote="not-a-remote")

    assert result["success"] is False
    assert result["error"]


def test_git_push_never_exposes_a_force_option(repo: Path) -> None:
    # A structural guarantee, not a behavioral one: there is simply no
    # parameter that could ever become --force.
    import inspect

    signature = inspect.signature(GitTools.git_push)
    assert "force" not in signature.parameters


# ---------------------------------------------------------------------------
# open_pull_request -- gh isn't installed here, so only the unavailable
# path is real; the "gh is available" path is faked.
# ---------------------------------------------------------------------------


def test_pr_tool_unavailable_without_gh_installed(repo: Path) -> None:
    tools = GitTools(repo)

    assert tools.pr_tool_available is False
    assert tools.gated_tool_names == ["git_push"]


def test_open_pull_request_requires_a_non_empty_title(repo: Path) -> None:
    tools = GitTools(repo)

    with pytest.raises(ValueError):
        tools.open_pull_request("  ")


def test_open_pull_request_reports_failure_when_unavailable(repo: Path) -> None:
    tools = GitTools(repo)

    result = tools.open_pull_request("My PR")

    assert result["success"] is False
    assert "gh" in result["error"]


def test_pr_tool_becomes_available_with_gh_and_a_github_remote(
    repo: Path, monkeypatch
) -> None:
    _run("remote", "add", "origin", "https://github.com/example/repo.git", cwd=repo)
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/gh" if name == "gh" else None)

    tools = GitTools(repo)

    assert tools.pr_tool_available is True
    assert tools.gated_tool_names == ["git_push", "open_pull_request"]


def test_register_git_tools_registers_open_pull_request_when_available(
    repo: Path, monkeypatch
) -> None:
    _run("remote", "add", "origin", "https://github.com/example/repo.git", cwd=repo)
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/gh" if name == "gh" else None)

    registry = ToolRegistry()
    register_git_tools(registry, repo)

    names = {schema["name"] for schema in registry.to_anthropic_tools()}
    assert "open_pull_request" in names


def test_open_pull_request_calls_gh_and_returns_the_url(repo: Path, monkeypatch) -> None:
    _run("remote", "add", "origin", "https://github.com/example/repo.git", cwd=repo)
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/gh" if name == "gh" else None)
    tools = GitTools(repo)
    assert tools.pr_tool_available is True

    captured = {}

    def fake_run(args, **kwargs):
        captured["args"] = args
        return subprocess.CompletedProcess(
            args, 0, stdout="https://github.com/example/repo/pull/1\n", stderr=""
        )

    monkeypatch.setattr("agentmeshai.tools.git.subprocess.run", fake_run)

    result = tools.open_pull_request("My PR", body="a body", base="main")

    assert result == {"success": True, "url": "https://github.com/example/repo/pull/1"}
    assert captured["args"][:2] == ["gh", "pr"]
    assert "--title" in captured["args"] and "My PR" in captured["args"]
    assert "--base" in captured["args"] and "main" in captured["args"]


def test_open_pull_request_reports_gh_failure(repo: Path, monkeypatch) -> None:
    _run("remote", "add", "origin", "https://github.com/example/repo.git", cwd=repo)
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/gh" if name == "gh" else None)
    tools = GitTools(repo)

    def fake_run(args, **kwargs):
        return subprocess.CompletedProcess(args, 1, stdout="", stderr="not authenticated")

    monkeypatch.setattr("agentmeshai.tools.git.subprocess.run", fake_run)

    result = tools.open_pull_request("My PR")

    assert result["success"] is False
    assert "not authenticated" in result["error"]


# ---------------------------------------------------------------------------
# Registered tools are callable through the registry
# ---------------------------------------------------------------------------


def test_git_status_tool_is_callable_through_the_registry(repo: Path) -> None:
    registry = ToolRegistry()
    register_git_tools(registry, repo)

    result = registry.get("git_status")()

    assert result["success"] is True
    assert result["branch"] == "main"
