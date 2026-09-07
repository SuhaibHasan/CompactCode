"""Tests for `agentmeshai.memory`: reading `COMPY.md` into a system
prompt, and appending to it via `append_memory_note`/`compy remember`/
`/remember`.

Real filesystem throughout (no mocking) -- matching this repo's own
testing philosophy for its file-editing/shell/git tools.
"""

from __future__ import annotations

import pytest

from agentmeshai.memory import (
    DEFAULT_MAX_MEMORY_CHARS,
    MEMORY_FILENAME,
    append_memory_note,
    build_system_prompt,
    load_project_memory,
    render_memory_section,
)


def test_load_project_memory_returns_none_when_file_is_absent(tmp_path) -> None:
    assert load_project_memory(tmp_path) is None


def test_load_project_memory_returns_none_for_whitespace_only_file(tmp_path) -> None:
    (tmp_path / MEMORY_FILENAME).write_text("   \n\n  ")

    assert load_project_memory(tmp_path) is None


def test_load_project_memory_reads_existing_content(tmp_path) -> None:
    (tmp_path / MEMORY_FILENAME).write_text("- Use uv, not pip, in this repo.\n")

    assert load_project_memory(tmp_path) == "- Use uv, not pip, in this repo."


def test_load_project_memory_truncates_past_max_chars(tmp_path) -> None:
    (tmp_path / MEMORY_FILENAME).write_text("x" * 100)

    result = load_project_memory(tmp_path, max_chars=20)

    assert result.startswith("x" * 20)
    assert "truncated 80 characters" in result


def test_load_project_memory_default_cap_is_generous(tmp_path) -> None:
    (tmp_path / MEMORY_FILENAME).write_text("x" * (DEFAULT_MAX_MEMORY_CHARS - 1))

    result = load_project_memory(tmp_path)

    assert "truncated" not in result


def test_render_memory_section_labels_the_block() -> None:
    section = render_memory_section("Use tabs, not spaces.")

    assert "Project memory (COMPY.md)" in section
    assert "Use tabs, not spaces." in section
    assert "End of project memory" in section


def test_build_system_prompt_returns_base_unchanged_without_a_memory_file(tmp_path) -> None:
    assert build_system_prompt("BASE", tmp_path) == "BASE"


def test_build_system_prompt_prepends_memory_when_present(tmp_path) -> None:
    (tmp_path / MEMORY_FILENAME).write_text("Always run `make check` before finishing.")

    result = build_system_prompt("BASE", tmp_path)

    assert result.endswith("BASE")
    assert "Always run `make check` before finishing." in result
    assert result.index("Always run") < result.index("BASE")


def test_append_memory_note_creates_the_file_with_a_header(tmp_path) -> None:
    path = append_memory_note(tmp_path, "Tests live in tests/, not test/.")

    assert path == tmp_path / MEMORY_FILENAME
    content = path.read_text()
    assert content.startswith("# Project memory")
    assert "- Tests live in tests/, not test/." in content


def test_append_memory_note_appends_to_an_existing_file(tmp_path) -> None:
    append_memory_note(tmp_path, "First note.")
    append_memory_note(tmp_path, "Second note.")

    content = (tmp_path / MEMORY_FILENAME).read_text()

    assert "- First note." in content
    assert "- Second note." in content
    assert content.index("First note") < content.index("Second note")


def test_append_memory_note_adds_a_newline_before_appending_if_missing(tmp_path) -> None:
    (tmp_path / MEMORY_FILENAME).write_text("no trailing newline")

    append_memory_note(tmp_path, "New note.")

    content = (tmp_path / MEMORY_FILENAME).read_text()
    assert content == "no trailing newline\n- New note.\n"


def test_append_memory_note_rejects_an_empty_note(tmp_path) -> None:
    with pytest.raises(ValueError):
        append_memory_note(tmp_path, "   ")

    assert not (tmp_path / MEMORY_FILENAME).exists()


# ---------------------------------------------------------------------------
# `compy remember` CLI
# ---------------------------------------------------------------------------


def test_cli_remember_creates_and_appends(tmp_path) -> None:
    from agentmeshai.cli import main

    exit_code = main(["remember", "Use ruff for linting.", "--project-root", str(tmp_path)])

    assert exit_code == 0
    assert "Use ruff for linting." in (tmp_path / MEMORY_FILENAME).read_text()


def test_cli_remember_rejects_an_empty_note(tmp_path) -> None:
    from agentmeshai.cli import main

    exit_code = main(["remember", "   ", "--project-root", str(tmp_path)])

    assert exit_code == 2
    assert not (tmp_path / MEMORY_FILENAME).exists()
