"""Safe file-editing tools: read_file, write_file, apply_patch.

All three are sandboxed to a project root and registered through the
ordinary :class:`~agentmeshai.registry.ToolRegistry`. ``apply_patch``'s
conflict check is deliberately simple: it refuses to touch a file it
hasn't seen a hash for in this run, and refuses again if the file's
current hash doesn't match that baseline — never guessing which version
is right.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Optional, Union

from ..models import ToolSchema
from ..registry import ToolRegistry

__all__ = [
    "FileEditingTools",
    "PathTraversalError",
    "PatchConflictError",
    "register_file_editing_tools",
]

_HUNK_HEADER = re.compile(r"^@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@")


class PathTraversalError(ValueError):
    """Raised when a tool call would touch a path outside the project root."""


class PatchConflictError(ValueError):
    """Raised when apply_patch cannot safely apply a diff.

    Covers every kind of conflict this tool refuses to guess through: the
    target file was never read in this run, it changed since it was last
    read (a hash mismatch against the recorded baseline), or a hunk's
    context/removed lines no longer match the file's current content.
    """


def _hash(text: str) -> str:
    """Return a content hash used purely for change detection, not security."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class FileEditingTools:
    """Read, write, and patch files within a sandboxed project root.

    One instance is meant to live for the lifetime of a single agent run:
    it remembers, per file, the content hash seen by the most recent
    :meth:`read_file` or :meth:`write_file` call, and :meth:`apply_patch`
    refuses to touch a file whose current on-disk hash doesn't match that
    baseline.

    Attributes:
        project_root: Directory every path is resolved and sandboxed
            against.
    """

    def __init__(self, project_root: Union[str, Path]) -> None:
        """Create the tools, sandboxed to ``project_root``.

        Args:
            project_root: Directory every path must resolve inside of.
        """
        self.project_root = Path(project_root).resolve()
        self._read_hashes: dict[Path, str] = {}

    def _resolve(self, path: str) -> Path:
        """Resolve ``path`` against the project root, refusing escape.

        Args:
            path: A path, relative or absolute, as supplied by the model.

        Returns:
            The resolved, absolute path.

        Raises:
            PathTraversalError: If the resolved path is not inside
                :attr:`project_root`.
        """
        candidate = (self.project_root / path).resolve()
        try:
            candidate.relative_to(self.project_root)
        except ValueError:
            raise PathTraversalError(
                f"Refusing to touch {path!r}: it resolves to {candidate}, "
                f"which is outside the project root {self.project_root}."
            ) from None
        return candidate

    def read_file(
        self, path: str, line_range: Optional[list[int]] = None
    ) -> str:
        """Read a file's content, recording its hash as this run's baseline.

        Args:
            path: Project-relative (or absolute-but-inside-root) file path.
            line_range: Optional ``[start, end]``, 1-indexed and inclusive.
                Omit to read the whole file.

        Returns:
            The file's content, or the selected line range.

        Raises:
            PathTraversalError: If ``path`` escapes the project root.
            FileNotFoundError: If the file does not exist.
            ValueError: If ``line_range`` is malformed.
        """
        resolved = self._resolve(path)
        content = resolved.read_text(encoding="utf-8")
        self._read_hashes[resolved] = _hash(content)

        if line_range is None:
            return content

        if len(line_range) != 2:
            raise ValueError(
                f"line_range must be [start, end], got {line_range!r}."
            )
        start, end = line_range
        if start < 1 or end < start:
            raise ValueError(
                f"line_range [{start}, {end}] is not a valid 1-indexed, "
                f"inclusive range."
            )
        lines = content.split("\n")
        return "\n".join(lines[start - 1 : end])

    def write_file(self, path: str, content: str) -> str:
        """Overwrite a file with ``content``, creating it if needed.

        Args:
            path: Project-relative (or absolute-but-inside-root) file path.
            content: The full new content of the file.

        Returns:
            A short confirmation message.

        Raises:
            PathTraversalError: If ``path`` escapes the project root.
        """
        resolved = self._resolve(path)
        resolved.parent.mkdir(parents=True, exist_ok=True)
        resolved.write_text(content, encoding="utf-8")
        self._read_hashes[resolved] = _hash(content)
        return f"Wrote {len(content)} characters to {path}."

    def apply_patch(self, path: str, diff: str) -> str:
        """Apply a unified-diff patch to a file already read in this run.

        Args:
            path: Project-relative (or absolute-but-inside-root) file path.
            diff: A unified-diff patch body (``@@ ... @@`` hunks), as
                produced by ``difflib.unified_diff`` or ``git diff``. Any
                ``---``/``+++`` file header lines before the first hunk
                are ignored.

        Returns:
            A short confirmation message.

        Raises:
            PathTraversalError: If ``path`` escapes the project root.
            PatchConflictError: If the file was never read in this run, has
                changed since it was, or a hunk's context/removed lines no
                longer match the file's current content. The file is never
                modified when this is raised.
        """
        resolved = self._resolve(path)
        current = resolved.read_text(encoding="utf-8") if resolved.exists() else ""
        current_hash = _hash(current)
        baseline_hash = self._read_hashes.get(resolved)

        if baseline_hash is None:
            raise PatchConflictError(
                f"Refusing to patch {path!r}: it has not been read in this "
                f"run, so there is no baseline to detect a conflicting "
                f"change against. Call read_file first."
            )
        if baseline_hash != current_hash:
            raise PatchConflictError(
                f"Refusing to patch {path!r}: its content has changed since "
                f"it was last read in this run. Re-read it, reconcile the "
                f"change, and generate a fresh patch."
            )

        patched = _apply_unified_diff(current, diff)
        resolved.write_text(patched, encoding="utf-8")
        self._read_hashes[resolved] = _hash(patched)
        return f"Applied patch to {path}."


def _apply_unified_diff(original: str, diff: str) -> str:
    """Apply a unified diff to ``original`` and return the patched text.

    Every hunk's context and removed lines must match ``original`` exactly
    at the position the diff claims — there is no fuzzy matching, so a
    stale or malformed patch fails loudly (:class:`PatchConflictError`)
    rather than being guessed at.
    """
    original_lines = original.split("\n")
    result: list[str] = []
    cursor = 0  # next unconsumed index into original_lines

    for start, body in _parse_hunks(diff):
        start_index = start - 1
        if start_index < cursor:
            raise PatchConflictError(
                f"Patch hunks overlap or are out of order (a hunk starting "
                f"at line {start} begins before line {cursor + 1}, which an "
                f"earlier hunk already consumed)."
            )
        result.extend(original_lines[cursor:start_index])
        cursor = start_index

        for tag, text in body:
            if tag in (" ", "-"):
                if cursor >= len(original_lines) or original_lines[cursor] != text:
                    actual = (
                        original_lines[cursor]
                        if cursor < len(original_lines)
                        else "<end of file>"
                    )
                    raise PatchConflictError(
                        f"Patch does not apply at line {cursor + 1}: "
                        f"expected {text!r}, found {actual!r}."
                    )
                if tag == " ":
                    result.append(text)
                cursor += 1
            elif tag == "+":
                result.append(text)
            # tag == "\\" is the "no newline at end of file" marker and
            # carries no line of its own.

    result.extend(original_lines[cursor:])
    return "\n".join(result)


def _parse_hunks(diff: str) -> list[tuple[int, list[tuple[str, str]]]]:
    """Parse unified-diff hunks into ``(original_start_line, body)`` pairs.

    Raises:
        PatchConflictError: If the diff has no ``@@`` hunk header, or a
            line inside a hunk doesn't start with one of the four unified
            diff markers.
    """
    hunks: list[tuple[int, list[tuple[str, str]]]] = []
    body: Optional[list[tuple[str, str]]] = None
    start = 0

    for line in diff.split("\n"):
        match = _HUNK_HEADER.match(line)
        if match:
            if body is not None:
                hunks.append((start, body))
            start = int(match.group(1))
            body = []
            continue
        if body is None:
            continue  # file header lines (---, +++) before the first hunk
        if line == "":
            body.append((" ", ""))
            continue
        tag, text = line[0], line[1:]
        if tag not in (" ", "-", "+", "\\"):
            raise PatchConflictError(f"Malformed patch line: {line!r}.")
        body.append((tag, text))

    if body is not None:
        hunks.append((start, body))

    if not hunks:
        raise PatchConflictError(
            "Patch contains no hunks (no '@@ ... @@' header found)."
        )

    return hunks


def register_file_editing_tools(
    registry: ToolRegistry,
    project_root: Union[str, Path],
    *,
    replace: bool = False,
) -> FileEditingTools:
    """Register read_file, write_file, and apply_patch on ``registry``.

    Args:
        registry: Registry to register into.
        project_root: Directory every path is sandboxed to.
        replace: Passed through to each ``registry.register`` call.

    Returns:
        The :class:`FileEditingTools` instance backing the registered
        tools — hold onto it if a caller needs to invoke the tools
        directly (as tests do) without going through the registry.
    """
    tools = FileEditingTools(project_root)

    registry.register(
        ToolSchema(
            name="read_file",
            description=(
                "Read a file's content, optionally restricted to a line "
                "range. Reading a file records it as this run's baseline "
                "for apply_patch's conflict check."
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
                        "Optional [start, end], 1-indexed and inclusive. "
                        "Omit to read the whole file."
                    ),
                },
            },
            required=["path"],
        ),
        tools.read_file,
        replace=replace,
    )

    registry.register(
        ToolSchema(
            name="write_file",
            description=(
                "Overwrite a file with new content, creating it (and any "
                "missing parent directories) if it doesn't exist. Refuses "
                "to write outside the project root."
            ),
            params={
                "path": {
                    "type": "string",
                    "description": "Path to the file, relative to the project root.",
                },
                "content": {
                    "type": "string",
                    "description": "The full new content of the file.",
                },
            },
            required=["path", "content"],
        ),
        tools.write_file,
        replace=replace,
    )

    registry.register(
        ToolSchema(
            name="apply_patch",
            description=(
                "Apply a unified-diff patch to a file that has already "
                "been read in this run. Fails loudly, without applying "
                "anything, if the file changed since it was read or if "
                "the patch's context no longer matches — never guesses or "
                "auto-resolves a conflict."
            ),
            params={
                "path": {
                    "type": "string",
                    "description": "Path to the file, relative to the project root.",
                },
                "diff": {
                    "type": "string",
                    "description": "A unified-diff patch body (@@ ... @@ hunks).",
                },
            },
            required=["path", "diff"],
        ),
        tools.apply_patch,
        replace=replace,
    )

    return tools
