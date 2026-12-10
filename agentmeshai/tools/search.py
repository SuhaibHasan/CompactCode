"""Fast, read-only codebase search: glob_files and search_text.

Before these existed, finding a file or a piece of text meant going
through run_command and shelling out to `find`/`grep`: slower, easy to
get the quoting wrong, subject to run_command's own output-truncation
rather than a result shape built for search, and blind to build/VCS
directories unless the command line excluded them by hand every time.
These give an agent fast, structured search without a shell round trip.

Both tools are sandboxed to a project root exactly like the file-editing
tools (:class:`~agentmeshai.tools.filesystem.PathTraversalError` on
escape), and both are read-only by construction — neither can mutate
anything, which is why scan mode's otherwise read_file-only registry can
register them too.
"""

from __future__ import annotations

import fnmatch
import os
import re
from pathlib import Path
from typing import Any, Iterator, Optional, Union

from ..models import ToolSchema
from ..registry import ToolRegistry
from .filesystem import PathTraversalError

__all__ = [
    "DEFAULT_EXCLUDED_DIRS",
    "DEFAULT_MAX_FILE_SIZE_BYTES",
    "DEFAULT_MAX_RESULTS",
    "SearchTools",
    "register_search_tools",
]

#: Directories never descended into — build artifacts and VCS metadata,
#: never what an agent is searching for, and often huge (this project's
#: own .venv, for one).
DEFAULT_EXCLUDED_DIRS = frozenset(
    {
        ".git",
        "__pycache__",
        ".venv",
        "venv",
        "env",
        "node_modules",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".tox",
        ".eggs",
        "dist",
        "build",
    }
)

#: Results capped here, independently for each tool — a runaway pattern
#: (e.g. "*") should never dump an unbounded result list into the
#: conversation the way an unbounded `run_command` output could.
DEFAULT_MAX_RESULTS = 200

#: search_text skips (and counts, rather than silently ignoring) any file
#: larger than this — a stray data file or lockfile shouldn't make one
#: search call slow or memory-heavy.
DEFAULT_MAX_FILE_SIZE_BYTES = 2_000_000


class SearchTools:
    """Read-only codebase search, sandboxed to a project root.

    Attributes:
        project_root: Directory every search is confined to; every result
            path is reported relative to this, regardless of which
            subdirectory a call searched under.
        excluded_dirs: Directory names never descended into.
        max_results: Cap shared by both tools' result lists.
        max_file_size_bytes: `search_text` skips any file larger than
            this rather than reading it.
    """

    def __init__(
        self,
        project_root: Union[str, Path],
        *,
        excluded_dirs: frozenset[str] = DEFAULT_EXCLUDED_DIRS,
        max_results: int = DEFAULT_MAX_RESULTS,
        max_file_size_bytes: int = DEFAULT_MAX_FILE_SIZE_BYTES,
    ) -> None:
        """Create the tools, sandboxed to ``project_root``.

        Args:
            project_root: Directory every path must resolve inside of.
            excluded_dirs: Directory names to prune from every search.
            max_results: Cap on how many files/matches either tool
                returns in one call.
            max_file_size_bytes: Cap on a single file's size for
                `search_text` to read; larger files are skipped and
                counted, not read.
        """
        self.project_root = Path(project_root).resolve()
        self.excluded_dirs = excluded_dirs
        self.max_results = max_results
        self.max_file_size_bytes = max_file_size_bytes

    def _resolve_dir(self, path: str) -> Path:
        """Resolve a starting directory, refusing to escape the root.

        Args:
            path: A path, relative or absolute, as supplied by the model.

        Returns:
            The resolved, absolute path.

        Raises:
            PathTraversalError: If the resolved path is not inside
                :attr:`project_root`.
            FileNotFoundError: If nothing exists at the resolved path.
        """
        candidate = (self.project_root / path).resolve()
        try:
            candidate.relative_to(self.project_root)
        except ValueError:
            raise PathTraversalError(
                f"Refusing to search {path!r}: it resolves to {candidate}, "
                f"which is outside the project root {self.project_root}."
            ) from None
        if not candidate.exists():
            raise FileNotFoundError(
                f"No such file or directory: {path!r} (resolved to {candidate})."
            )
        return candidate

    def _match_base(self, start: Path) -> Path:
        """The directory a result's path is matched relative to.

        Ordinarily just ``start`` itself — but when ``start`` names a
        single file rather than a directory, matching "relative to
        itself" would always degenerate to ``"."``, so the match base is
        that file's parent instead (its pattern is then just the
        filename, exactly as if ``path`` had named its containing
        directory and the pattern matched only that one file).
        """
        return start if start.is_dir() else start.parent

    def _iter_files(self, start: Path) -> Iterator[Path]:
        """Yield every file under ``start``, pruning excluded directories.

        Deterministic order (both directories and files sorted at each
        level) so results don't depend on filesystem/platform iteration
        order — the same reason the rest of this framework prefers
        deterministic behavior wherever it costs nothing to have it.
        """
        if start.is_file():
            yield start
            return
        for root, dirnames, filenames in os.walk(start):
            dirnames[:] = sorted(
                d for d in dirnames if d not in self.excluded_dirs
            )
            for filename in sorted(filenames):
                yield Path(root) / filename

    def glob_files(self, pattern: str, path: str = ".") -> dict[str, Any]:
        """Find files under ``path`` whose relative path matches ``pattern``.

        Args:
            pattern: A shell-style wildcard pattern (`fnmatch`), matched
                against each file's path relative to ``path`` — e.g.
                ``"*.py"`` matches every ``.py`` file at any depth (`*`
                matches across directory separators, so ``"*.py"`` and
                ``"**/*.py"`` behave identically here), and
                ``"src/*.ts"`` matches only directly under ``src/``.
            path: Subdirectory to search under, relative to the project
                root. Defaults to the whole project.

        Returns:
            ``{"files": [...], "count": N, "truncated": bool}`` — paths
            relative to the project root, sorted, capped at
            :attr:`max_results` (``truncated`` is ``True`` if the cap was
            hit before every match was collected).

        Raises:
            PathTraversalError: If ``path`` escapes the project root.
            FileNotFoundError: If ``path`` doesn't exist.
        """
        start = self._resolve_dir(path)
        match_base = self._match_base(start)
        matches: list[str] = []
        truncated = False

        for file in self._iter_files(start):
            search_relative = file.relative_to(match_base).as_posix()
            if not fnmatch.fnmatch(search_relative, pattern):
                continue
            if len(matches) >= self.max_results:
                truncated = True
                break
            matches.append(file.relative_to(self.project_root).as_posix())

        return {"files": matches, "count": len(matches), "truncated": truncated}

    def search_text(
        self,
        pattern: str,
        path: str = ".",
        file_pattern: Optional[str] = None,
        case_sensitive: bool = True,
    ) -> dict[str, Any]:
        """Search file contents under ``path`` for a regular expression.

        Args:
            pattern: Regular expression, applied per line via
                ``re.search`` (not anchored to the whole line).
            path: Subdirectory to search under, relative to the project
                root. Defaults to the whole project.
            file_pattern: Restrict to files whose path relative to
                ``path`` matches this wildcard (same matching rule as
                `glob_files`), e.g. ``"*.py"``. Omit to search every file.
            case_sensitive: Whether the match is case-sensitive.

        Returns:
            ``{"matches": [{"file", "line", "text"}, ...], "count": N,
            "truncated": bool, "files_searched": N, "files_skipped_binary":
            N, "files_skipped_large": N}`` — matches capped at
            :attr:`max_results`; a file this couldn't decode as UTF-8, or
            larger than :attr:`max_file_size_bytes`, is skipped and
            counted rather than silently dropped or read anyway.

        Raises:
            PathTraversalError: If ``path`` escapes the project root.
            FileNotFoundError: If ``path`` doesn't exist.
            re.error: If ``pattern`` is not a valid regular expression.
        """
        start = self._resolve_dir(path)
        match_base = self._match_base(start)
        regex = re.compile(pattern, 0 if case_sensitive else re.IGNORECASE)

        matches: list[dict[str, Any]] = []
        files_searched = 0
        files_skipped_binary = 0
        files_skipped_large = 0
        truncated = False

        for file in self._iter_files(start):
            search_relative = file.relative_to(match_base).as_posix()
            if file_pattern is not None and not fnmatch.fnmatch(
                search_relative, file_pattern
            ):
                continue

            if file.stat().st_size > self.max_file_size_bytes:
                files_skipped_large += 1
                continue
            try:
                text = file.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                files_skipped_binary += 1
                continue
            files_searched += 1

            relative = file.relative_to(self.project_root).as_posix()
            for line_no, line in enumerate(text.splitlines(), start=1):
                if not regex.search(line):
                    continue
                if len(matches) >= self.max_results:
                    truncated = True
                    break
                matches.append({"file": relative, "line": line_no, "text": line})
            if truncated:
                break

        return {
            "matches": matches,
            "count": len(matches),
            "truncated": truncated,
            "files_searched": files_searched,
            "files_skipped_binary": files_skipped_binary,
            "files_skipped_large": files_skipped_large,
        }


def register_search_tools(
    registry: ToolRegistry,
    project_root: Union[str, Path],
    *,
    max_results: int = DEFAULT_MAX_RESULTS,
    replace: bool = False,
) -> SearchTools:
    """Register glob_files and search_text on ``registry``.

    Args:
        registry: Registry to register into.
        project_root: Directory every search is sandboxed to.
        max_results: Cap on results either tool returns in one call.
        replace: Passed through to ``registry.register``.

    Returns:
        The :class:`SearchTools` instance backing both registered tools.
    """
    tools = SearchTools(project_root, max_results=max_results)

    registry.register(
        ToolSchema(
            name="glob_files",
            description=(
                "Find files by name pattern (e.g. '*.py', 'test_*.py'). "
                "Fast, read-only. Skips build/VCS directories (.git, "
                "node_modules, .venv, __pycache__, and similar) "
                "automatically. Prefer this over run_command with `find`."
            ),
            params={
                "pattern": {
                    "type": "string",
                    "description": (
                        "Shell-style wildcard pattern matched against "
                        "each file's path relative to `path` (or the "
                        "project root if omitted), e.g. '*.py' matches "
                        "every .py file at any depth."
                    ),
                },
                "path": {
                    "type": "string",
                    "description": (
                        "Subdirectory to search under, relative to the "
                        "project root. Omit to search the whole project."
                    ),
                },
            },
            required=["pattern"],
        ),
        tools.glob_files,
        replace=replace,
    )

    registry.register(
        ToolSchema(
            name="search_text",
            description=(
                "Search file contents for a regular expression, across "
                "the project (or one subdirectory). Fast, read-only. "
                "Returns matching file:line:text, not full file contents "
                "— use read_file to see more context around a match. "
                "Prefer this over run_command with `grep`."
            ),
            params={
                "pattern": {
                    "type": "string",
                    "description": "Regular expression, applied per line.",
                },
                "path": {
                    "type": "string",
                    "description": (
                        "Subdirectory to search under, relative to the "
                        "project root. Omit to search the whole project."
                    ),
                },
                "file_pattern": {
                    "type": "string",
                    "description": (
                        "Restrict to files whose relative path matches "
                        "this wildcard, e.g. '*.py'. Omit to search "
                        "every file."
                    ),
                },
                "case_sensitive": {
                    "type": "boolean",
                    "description": "Defaults to true.",
                },
            },
            required=["pattern"],
        ),
        tools.search_text,
        replace=replace,
    )

    return tools
