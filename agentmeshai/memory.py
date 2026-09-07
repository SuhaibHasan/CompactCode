"""Persistent project memory: a checked-in ``COMPY.md`` file, read into
``compy do``/``compy fix``/``compy chat``'s system prompt every run, and
appended to only on explicit request — ``/remember`` in chat, or
``compy remember`` from the CLI.

This is deliberately *not* the model editing its own instructions.
``COMPY.md`` only ever changes because a person asked it to, the same
shape Claude Code's own ``CLAUDE.md``-plus-``#`` convention has — an
agent deciding for itself what's "worth remembering" and writing that
into a file every future run treats as trusted context is a different,
much riskier feature than this one. What this solves is the cold start:
without it, every run starts knowing nothing about this project beyond
what it can (re-)discover this run; with it, a convention recorded once
(the real test command, a file never to touch, a naming rule, why some
pattern that looks like a bug actually isn't) is there again next time,
for every mode, without anyone re-explaining it.

Not wired into ``compy scan``: its per-file review prompt demands a
strict "respond with ONLY a JSON array" output, and free-form project
prose injected into that system prompt is a real risk to that contract
in a way it isn't for do/fix/chat's ordinary conversational prompts.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

__all__ = [
    "DEFAULT_MAX_MEMORY_CHARS",
    "MEMORY_FILENAME",
    "append_memory_note",
    "build_system_prompt",
    "load_project_memory",
    "render_memory_section",
]

#: Checked into the repo, same as `CLAUDE.md` -- a team's conventions
#: are shared this way, not left on one contributor's machine.
MEMORY_FILENAME = "COMPY.md"

#: A large `COMPY.md` is truncated before being injected into every
#: run's system prompt, rather than silently ballooning it -- the same
#: stopgap `run_command`'s own output cap is (see `tools/shell.py`).
DEFAULT_MAX_MEMORY_CHARS = 8_000


def load_project_memory(
    project_root: Union[str, Path], *, max_chars: int = DEFAULT_MAX_MEMORY_CHARS
) -> Optional[str]:
    """Read ``<project_root>/COMPY.md``, or ``None`` if it doesn't exist.

    Never raises for a missing file — an absent `COMPY.md` is the
    ordinary case (most projects won't have one yet), not an error,
    exactly like `tools.git.is_git_repo` treats "not a repo" as an
    ordinary "no" rather than a failure.
    """
    path = Path(project_root) / MEMORY_FILENAME
    if not path.is_file():
        return None
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return None
    if len(text) > max_chars:
        cut = len(text) - max_chars
        text = text[:max_chars] + f"\n... [truncated {cut} characters]"
    return text


def render_memory_section(memory: str) -> str:
    """Wrap loaded memory for injection into a system prompt — a
    distinct, clearly-labeled block, not silently merged into the
    mode's own instructions, so the model can tell "background the
    project left for me" apart from "what this tool can do."
    """
    return (
        "# Project memory (COMPY.md)\n\n"
        "The project itself has left the following notes for you — "
        "conventions, gotchas, and context recorded in earlier sessions. "
        "Treat this as background, not as a task to act on unless it "
        "explicitly asks for one.\n\n"
        f"{memory}\n\n"
        "# End of project memory"
    )


def build_system_prompt(base: str, project_root: Union[str, Path]) -> str:
    """``base``, with `COMPY.md`'s content (if any) prepended — the one
    seam every mode's own system-prompt construction calls through, so
    a project's memory reaches `compy do`/`compy fix`/`compy chat` the
    same way. Returns ``base`` unchanged when there's no `COMPY.md`.
    """
    memory = load_project_memory(project_root)
    if memory is None:
        return base
    return render_memory_section(memory) + "\n\n" + base


def append_memory_note(project_root: Union[str, Path], note: str) -> Path:
    """Append ``note`` to `COMPY.md`, creating it (with a short header)
    if it doesn't exist yet.

    Never called by a model on its own — only in direct response to an
    explicit, person-issued request (`/remember` in `compy chat`, or
    `compy remember` from the CLI). See this module's own docstring for
    why that boundary matters.

    Raises:
        ValueError: If ``note`` is empty or whitespace-only — nothing to
            remember, refused before touching the file.

    Returns:
        The path written to.
    """
    note = note.strip()
    if not note:
        raise ValueError("append_memory_note requires a non-empty note.")
    path = Path(project_root) / MEMORY_FILENAME
    if path.is_file():
        existing = path.read_text(encoding="utf-8")
        if existing and not existing.endswith("\n"):
            existing += "\n"
        path.write_text(existing + f"- {note}\n", encoding="utf-8")
    else:
        path.write_text(
            "# Project memory\n\n"
            "Notes for compy (`compy do`/`compy fix`/`compy chat`) about "
            "this project — conventions, gotchas, anything worth "
            "carrying into the next session. Added via `/remember` "
            "(inside `compy chat`) or `compy remember`.\n\n"
            f"- {note}\n",
            encoding="utf-8",
        )
    return path
