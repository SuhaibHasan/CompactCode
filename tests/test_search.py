"""Tests for glob_files/search_text: fast, read-only codebase search.

Exercised against real files under a temporary project root, exactly like
tests/test_tools.py does for the file-editing/shell tools — no mocking of
the filesystem.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from agentmeshai.registry import ToolRegistry
from agentmeshai.tools import register_default_tools
from agentmeshai.tools.filesystem import PathTraversalError
from agentmeshai.tools.search import SearchTools, register_search_tools


@pytest.fixture
def project(tmp_path: Path) -> Path:
    """A small real project tree, including the noise a real repo has."""
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "app.py").write_text("def handler():\n    return TODO\n")
    (tmp_path / "src" / "util.py").write_text("def helper():\n    pass\n")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_app.py").write_text("def test_handler():\n    pass\n")
    (tmp_path / "README.md").write_text("# Project\nTODO: write docs.\n")

    # Noise that a real repo has and a search should never wade through.
    (tmp_path / ".git" / "objects").mkdir(parents=True)
    (tmp_path / ".git" / "objects" / "pack").write_text("TODO fake git internals")
    (tmp_path / "node_modules" / "pkg").mkdir(parents=True)
    (tmp_path / "node_modules" / "pkg" / "index.js").write_text("// TODO\n")
    (tmp_path / "__pycache__").mkdir()
    (tmp_path / "__pycache__" / "app.cpython-311.pyc").write_text("TODO binary-ish")

    return tmp_path


# ---------------------------------------------------------------------------
# glob_files
# ---------------------------------------------------------------------------


def test_glob_files_finds_matches_at_any_depth(project: Path) -> None:
    tools = SearchTools(project)

    result = tools.glob_files("*.py")

    assert result["truncated"] is False
    assert set(result["files"]) == {
        "src/app.py",
        "src/util.py",
        "tests/test_app.py",
    }
    assert result["count"] == 3


def test_glob_files_excludes_noise_directories_by_default(project: Path) -> None:
    tools = SearchTools(project)

    result = tools.glob_files("*")

    assert not any(".git" in f for f in result["files"])
    assert not any("node_modules" in f for f in result["files"])
    assert not any("__pycache__" in f for f in result["files"])


def test_glob_files_scoped_to_a_subdirectory(project: Path) -> None:
    tools = SearchTools(project)

    result = tools.glob_files("*.py", path="tests")

    assert result["files"] == ["tests/test_app.py"]


def test_glob_files_matches_a_single_file_target(project: Path) -> None:
    tools = SearchTools(project)

    result = tools.glob_files("*.py", path="src/app.py")

    assert result["files"] == ["src/app.py"]


def test_glob_files_reports_truncation_past_max_results(project: Path) -> None:
    tools = SearchTools(project, max_results=2)

    result = tools.glob_files("*.py")

    assert len(result["files"]) == 2
    assert result["truncated"] is True


def test_glob_files_refuses_path_traversal(project: Path) -> None:
    tools = SearchTools(project)

    with pytest.raises(PathTraversalError):
        tools.glob_files("*", path="..")


def test_glob_files_raises_for_a_nonexistent_path(project: Path) -> None:
    tools = SearchTools(project)

    with pytest.raises(FileNotFoundError):
        tools.glob_files("*", path="does/not/exist")


def test_glob_files_results_are_relative_to_project_root_not_the_search_path(
    project: Path,
) -> None:
    tools = SearchTools(project)

    result = tools.glob_files("*.py", path="src")

    assert result["files"] == ["src/app.py", "src/util.py"]


# ---------------------------------------------------------------------------
# search_text
# ---------------------------------------------------------------------------


def test_search_text_finds_matching_lines(project: Path) -> None:
    tools = SearchTools(project)

    result = tools.search_text("TODO")

    matches = {(m["file"], m["line"]) for m in result["matches"]}
    assert ("src/app.py", 2) in matches
    assert ("README.md", 2) in matches
    # Noise directories are never even opened.
    assert not any(".git" in f or "node_modules" in f for f, _ in matches)


def test_search_text_reports_match_text(project: Path) -> None:
    tools = SearchTools(project)

    result = tools.search_text("def \\w+")

    app_match = next(m for m in result["matches"] if m["file"] == "src/app.py")
    assert app_match["text"] == "def handler():"
    assert app_match["line"] == 1


def test_search_text_case_insensitive(project: Path) -> None:
    tools = SearchTools(project)

    result = tools.search_text("todo", case_sensitive=False)

    assert any(m["file"] == "src/app.py" for m in result["matches"])


def test_search_text_is_case_sensitive_by_default(project: Path) -> None:
    tools = SearchTools(project)

    result = tools.search_text("todo")

    assert result["matches"] == []


def test_search_text_file_pattern_restricts_which_files_are_searched(
    project: Path,
) -> None:
    tools = SearchTools(project)

    result = tools.search_text("TODO", file_pattern="*.md")

    assert {m["file"] for m in result["matches"]} == {"README.md"}
    assert result["files_searched"] == 1


def test_search_text_scoped_to_a_subdirectory(project: Path) -> None:
    tools = SearchTools(project)

    result = tools.search_text("TODO", path="src")

    assert {m["file"] for m in result["matches"]} == {"src/app.py"}


def test_search_text_skips_undecodable_files_and_reports_it(project: Path) -> None:
    tools = SearchTools(project)
    (project / "binary.dat").write_bytes(b"\xff\xfe\x00\x01TODO\xff")

    result = tools.search_text("TODO")

    assert not any(m["file"] == "binary.dat" for m in result["matches"])
    assert result["files_skipped_binary"] >= 1


def test_search_text_skips_oversized_files_and_reports_it(project: Path) -> None:
    tools = SearchTools(project, max_file_size_bytes=10)

    result = tools.search_text("TODO")

    # src/app.py ("def handler():\n    return TODO\n") is well over 10 bytes.
    assert not any(m["file"] == "src/app.py" for m in result["matches"])
    assert result["files_skipped_large"] >= 1


def test_search_text_reports_truncation_past_max_results(project: Path) -> None:
    tools = SearchTools(project, max_results=1)

    result = tools.search_text("TODO")

    assert len(result["matches"]) == 1
    assert result["truncated"] is True


def test_search_text_invalid_regex_raises(project: Path) -> None:
    tools = SearchTools(project)

    with pytest.raises(re.error):
        tools.search_text("(unclosed")


def test_search_text_refuses_path_traversal(project: Path) -> None:
    tools = SearchTools(project)

    with pytest.raises(PathTraversalError):
        tools.search_text("TODO", path="..")


def test_search_text_raises_for_a_nonexistent_path(project: Path) -> None:
    tools = SearchTools(project)

    with pytest.raises(FileNotFoundError):
        tools.search_text("TODO", path="does/not/exist")


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------


def test_register_search_tools_registers_both_with_valid_schemas(project: Path) -> None:
    registry = ToolRegistry()
    register_search_tools(registry, project)

    schemas = {schema.name: schema for schema in registry.all_schemas()}
    assert set(schemas) == {"glob_files", "search_text"}
    assert schemas["glob_files"].required == ["pattern"]
    assert schemas["search_text"].required == ["pattern"]


def test_register_search_tools_via_the_registry_round_trips(project: Path) -> None:
    registry = ToolRegistry()
    register_search_tools(registry, project)

    result = registry.get("glob_files")(pattern="*.py")
    assert "src/app.py" in result["files"]


def test_register_default_tools_includes_search_tools(project: Path) -> None:
    registry = ToolRegistry()
    files, shell, search, _, _, _ = register_default_tools(registry, project)

    assert isinstance(search, SearchTools)
    names = {schema.name for schema in registry.all_schemas()}
    assert {"glob_files", "search_text"} <= names
