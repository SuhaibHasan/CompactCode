"""Integration tests for the Step 1 file-editing and shell tools.

Every tool is exercised through a real :class:`ToolRegistry` and against
real files/processes under a temporary project root — no mocking of the
filesystem or subprocess layer — including each tool's failure paths.
"""

from __future__ import annotations

import difflib
import sys
import time
from pathlib import Path

import pytest

from agentmeshai.registry import ToolRegistry
from agentmeshai.tools import (
    CommandTimeoutError,
    PathEscapesSandboxError,
    PathTraversalError,
    PatchConflictError,
    register_default_tools,
    register_read_only_tools,
)


@pytest.fixture
def project(tmp_path: Path) -> Path:
    """A small real project directory to sandbox the tools to."""
    (tmp_path / "src").mkdir()
    return tmp_path


def make_diff(path: str, before: str, after: str) -> str:
    """Build a real unified diff the way an agent would generate one."""
    diff_lines = difflib.unified_diff(
        before.split("\n"),
        after.split("\n"),
        fromfile=path,
        tofile=path,
        lineterm="",
    )
    return "\n".join(diff_lines)


# ---------------------------------------------------------------------------
# read_file / write_file — success paths
# ---------------------------------------------------------------------------


def test_write_file_then_read_file_round_trips(project: Path) -> None:
    registry = ToolRegistry()
    files, _, _, _, _, _ = register_default_tools(registry, project)

    result = registry.get("write_file")(path="src/greeting.py", content="print('hi')\n")
    assert "greeting.py" in result

    content = registry.get("read_file")(path="src/greeting.py")
    assert content == "print('hi')\n"
    assert (project / "src" / "greeting.py").read_text() == "print('hi')\n"


def test_read_file_with_line_range(project: Path) -> None:
    registry = ToolRegistry()
    register_default_tools(registry, project)
    registry.get("write_file")(
        path="lines.txt", content="one\ntwo\nthree\nfour\nfive"
    )

    excerpt = registry.get("read_file")(path="lines.txt", line_range=[2, 4])

    assert excerpt == "two\nthree\nfour"


def test_write_file_creates_missing_parent_directories(project: Path) -> None:
    registry = ToolRegistry()
    register_default_tools(registry, project)

    registry.get("write_file")(path="deep/nested/dir/file.txt", content="ok")

    assert (project / "deep" / "nested" / "dir" / "file.txt").read_text() == "ok"


# ---------------------------------------------------------------------------
# write_file / read_file — path traversal (failure path)
# ---------------------------------------------------------------------------


def test_write_file_refuses_path_traversal(project: Path) -> None:
    registry = ToolRegistry()
    register_default_tools(registry, project)

    with pytest.raises(PathTraversalError):
        registry.get("write_file")(path="../outside.txt", content="nope")

    assert not (project.parent / "outside.txt").exists()


def test_read_file_refuses_path_traversal(project: Path) -> None:
    registry = ToolRegistry()
    register_default_tools(registry, project)
    escape_target = project.parent / "secret.txt"
    escape_target.write_text("top secret")

    with pytest.raises(PathTraversalError):
        registry.get("read_file")(path="../secret.txt")


def test_write_file_refuses_absolute_path_outside_root(project: Path) -> None:
    registry = ToolRegistry()
    register_default_tools(registry, project)

    with pytest.raises(PathTraversalError):
        registry.get("write_file")(path="/etc/passwd", content="pwned")


# ---------------------------------------------------------------------------
# apply_patch — success path
# ---------------------------------------------------------------------------


def test_apply_patch_applies_a_real_patch_after_read(project: Path) -> None:
    registry = ToolRegistry()
    files, _, _, _, _, _ = register_default_tools(registry, project)
    before = "def greet():\n    return 'hi'\n"
    after = "def greet():\n    return 'hello'\n"
    registry.get("write_file")(path="app.py", content=before)

    registry.get("read_file")(path="app.py")
    diff = make_diff("app.py", before, after)
    result = registry.get("apply_patch")(path="app.py", diff=diff)

    assert "app.py" in result
    assert (project / "app.py").read_text() == after


def test_apply_patch_updates_baseline_so_a_second_patch_can_follow(
    project: Path,
) -> None:
    registry = ToolRegistry()
    register_default_tools(registry, project)
    v1 = "line one\nline two\nline three\n"
    v2 = "line one\nline TWO\nline three\n"
    v3 = "line one\nline TWO\nline THREE\n"
    registry.get("write_file")(path="f.txt", content=v1)
    registry.get("read_file")(path="f.txt")

    registry.get("apply_patch")(path="f.txt", diff=make_diff("f.txt", v1, v2))
    # No re-read needed: apply_patch records its own result as the new
    # baseline, so a second patch against the file it just produced works.
    registry.get("apply_patch")(path="f.txt", diff=make_diff("f.txt", v2, v3))

    assert (project / "f.txt").read_text() == v3


# ---------------------------------------------------------------------------
# apply_patch — conflict (failure) paths
# ---------------------------------------------------------------------------


def test_apply_patch_refuses_a_file_never_read_in_this_run(project: Path) -> None:
    registry = ToolRegistry()
    register_default_tools(registry, project)
    before = "a\nb\nc\n"
    (project / "untouched.txt").write_text(before)

    with pytest.raises(PatchConflictError):
        registry.get("apply_patch")(
            path="untouched.txt", diff=make_diff("untouched.txt", before, "a\nB\nc\n")
        )

    assert (project / "untouched.txt").read_text() == before


def test_apply_patch_refuses_when_file_changed_since_read(project: Path) -> None:
    registry = ToolRegistry()
    register_default_tools(registry, project)
    original = "alpha\nbeta\ngamma\n"
    registry.get("write_file")(path="shared.txt", content=original)
    registry.get("read_file")(path="shared.txt")

    # Someone/something else changes the file after our read but before
    # our patch — e.g. another tool call, another agent, a human editor.
    (project / "shared.txt").write_text("alpha\nBETA-EXTERNAL-EDIT\ngamma\n")

    diff = make_diff("shared.txt", original, "alpha\nbeta-changed\ngamma\n")
    with pytest.raises(PatchConflictError, match="changed since"):
        registry.get("apply_patch")(path="shared.txt", diff=diff)

    # The file must be left exactly as the external edit left it — no
    # guessing, no silent overwrite.
    assert (project / "shared.txt").read_text() == "alpha\nBETA-EXTERNAL-EDIT\ngamma\n"


def test_apply_patch_refuses_when_hunk_context_does_not_match(project: Path) -> None:
    registry = ToolRegistry()
    register_default_tools(registry, project)
    content = "one\ntwo\nthree\n"
    registry.get("write_file")(path="stale.txt", content=content)
    registry.get("read_file")(path="stale.txt")

    stale_diff = make_diff("stale.txt", "one\nTWO\nthree\n", "one\nTWO-EDITED\nthree\n")

    with pytest.raises(PatchConflictError):
        registry.get("apply_patch")(path="stale.txt", diff=stale_diff)

    assert (project / "stale.txt").read_text() == content


def test_apply_patch_refuses_path_traversal(project: Path) -> None:
    registry = ToolRegistry()
    register_default_tools(registry, project)

    with pytest.raises(PathTraversalError):
        registry.get("apply_patch")(path="../escape.txt", diff="@@ -1,1 +1,1 @@\n-a\n+b")


# ---------------------------------------------------------------------------
# run_command — success path
# ---------------------------------------------------------------------------


def test_run_command_captures_stdout_stderr_and_exit_code(project: Path) -> None:
    registry = ToolRegistry()
    register_default_tools(registry, project)
    script = (
        "import sys; "
        "sys.stdout.write('out-line\\n'); "
        "sys.stderr.write('err-line\\n'); "
        "sys.exit(3)"
    )

    result = registry.get("run_command")(cmd=f"{sys.executable} -c \"{script}\"")

    assert result["returncode"] == 3
    assert "out-line" in result["stdout"]
    assert "err-line" in result["stderr"]
    assert result["stdout_truncated"] is False
    assert result["stderr_truncated"] is False


def test_run_command_runs_with_cwd_set_to_the_project_root(project: Path) -> None:
    registry = ToolRegistry()
    register_default_tools(registry, project)
    (project / "marker.txt").write_text("here")

    result = registry.get("run_command")(cmd=f"{sys.executable} -c \"import os; print(os.getcwd())\"")

    assert result["stdout"].strip() == str(project.resolve())


def test_run_command_truncates_long_output(project: Path) -> None:
    registry = ToolRegistry()
    _, shell, _, _, _, _ = register_default_tools(registry, project)
    shell.max_output_chars = 100
    script = "print('x' * 5000)"

    result = registry.get("run_command")(cmd=f"{sys.executable} -c \"{script}\"")

    assert result["stdout_truncated"] is True
    assert len(result["stdout"]) < 5000
    assert "truncated" in result["stdout"]


# ---------------------------------------------------------------------------
# run_command — timeout (failure path)
# ---------------------------------------------------------------------------


def test_run_command_enforces_timeout(project: Path) -> None:
    registry = ToolRegistry()
    register_default_tools(registry, project)
    script = "import time; time.sleep(5)"

    started = time.monotonic()
    with pytest.raises(CommandTimeoutError):
        registry.get("run_command")(
            cmd=f"{sys.executable} -c \"{script}\"", timeout=0.5
        )
    elapsed = time.monotonic() - started

    # Generous upper bound: proves the call didn't wait out the full sleep.
    assert elapsed < 4.0


def test_run_command_uses_default_timeout_when_none_given(project: Path) -> None:
    registry = ToolRegistry()
    _, shell, _, _, _, _ = register_default_tools(registry, project, default_timeout=0.5)
    script = "import time; time.sleep(5)"

    with pytest.raises(CommandTimeoutError):
        registry.get("run_command")(cmd=f"{sys.executable} -c \"{script}\"")


# ---------------------------------------------------------------------------
# run_command — confine_paths (opt-in path confinement)
# ---------------------------------------------------------------------------


def test_confine_paths_is_off_by_default(project: Path) -> None:
    """The existing, documented behavior: an absolute path outside the
    project root is not blocked unless confine_paths is turned on."""
    registry = ToolRegistry()
    register_default_tools(registry, project)

    result = registry.get("run_command")(cmd="ls /")

    assert result["returncode"] == 0  # ran for real -- nothing refused it


def test_confine_paths_refuses_an_absolute_path_outside_the_root(project: Path) -> None:
    registry = ToolRegistry()
    register_default_tools(registry, project, confine_command_paths=True)

    with pytest.raises(PathEscapesSandboxError, match="/etc/passwd"):
        registry.get("run_command")(cmd="cat /etc/passwd")


def test_confine_paths_refuses_traversal_out_of_the_root(project: Path) -> None:
    registry = ToolRegistry()
    register_default_tools(registry, project, confine_command_paths=True)

    with pytest.raises(PathEscapesSandboxError):
        registry.get("run_command")(cmd="cat ../../etc/passwd")


def test_confine_paths_refuses_an_absolute_executable_outside_the_root(
    project: Path,
) -> None:
    """The command name itself is checked too, not just its arguments."""
    registry = ToolRegistry()
    register_default_tools(registry, project, confine_command_paths=True)

    with pytest.raises(PathEscapesSandboxError):
        registry.get("run_command")(cmd=f"{sys.executable} -c \"print(1)\"")


def test_confine_paths_allows_a_relative_path_inside_the_root(project: Path) -> None:
    (project / "src" / "notes.txt").write_text("hello\n")
    registry = ToolRegistry()
    register_default_tools(registry, project, confine_command_paths=True)

    # "src/notes.txt" contains a separator, so _looks_like_path checks it --
    # unlike a bare "notes.txt", which the next test covers instead.
    result = registry.get("run_command")(cmd="cat src/notes.txt")

    assert result["returncode"] == 0
    assert "hello" in result["stdout"]


def test_confine_paths_allows_a_bare_word_with_no_separator(project: Path) -> None:
    """A flag or plain word never gets treated as a path, even when it
    happens to name a real absolute-path-only concept like a Python
    module -- only tokens containing a path separator are checked."""
    registry = ToolRegistry()
    register_default_tools(registry, project, confine_command_paths=True)

    result = registry.get("run_command")(cmd="echo hello")

    assert result["returncode"] == 0
    assert result["stdout"].strip() == "hello"


def test_confine_paths_never_actually_runs_the_refused_command(project: Path) -> None:
    """The refusal happens before subprocess.run -- proven by a marker
    file the command would have created if it had actually executed."""
    registry = ToolRegistry()
    register_default_tools(registry, project, confine_command_paths=True)
    marker = project.parent / "escaped.txt"

    with pytest.raises(PathEscapesSandboxError):
        registry.get("run_command")(cmd=f"touch {marker}")

    assert not marker.exists()


# ---------------------------------------------------------------------------
# Registration shape
# ---------------------------------------------------------------------------


def test_register_default_tools_renders_valid_anthropic_tool_schemas(
    project: Path,
) -> None:
    registry = ToolRegistry()
    register_default_tools(registry, project)

    names = {schema["name"] for schema in registry.to_anthropic_tools()}
    assert names == {
        "read_file",
        "write_file",
        "apply_patch",
        "run_command",
        "glob_files",
        "search_text",
        "web_fetch",
        "read_image",
    }
    no_path_param = {"run_command", "glob_files", "search_text", "web_fetch"}
    for schema in registry.to_anthropic_tools():
        assert schema["input_schema"]["type"] == "object"
        assert (
            "path" in schema["input_schema"]["properties"]
            or schema["name"] in no_path_param
        )


def test_register_read_only_tools_registers_exactly_the_safe_three(project) -> None:
    registry = ToolRegistry()

    register_read_only_tools(registry, project)

    names = {schema["name"] for schema in registry.to_anthropic_tools()}
    assert names == {"read_file", "glob_files", "search_text"}


def test_register_read_only_tools_read_file_is_actually_callable(project) -> None:
    (project / "notes.txt").write_text("hello\n")
    registry = ToolRegistry()

    register_read_only_tools(registry, project)

    result = registry.get("read_file")(path="notes.txt")
    assert result == "hello\n"
