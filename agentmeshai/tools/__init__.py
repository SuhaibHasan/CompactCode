"""File-editing, search, shell, web, image, and git tools for the coding-agent build.

These are ordinary tools registered through the same
:class:`~agentmeshai.registry.ToolRegistry` as any other tool — nothing
about the agent loop, executor, cache, or approval gate needed to change to
add them. A tool named here can be listed in
:attr:`~agentmeshai.models.AgentConfig.requires_approval_for` to run
through the existing approval gate with no further wiring.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

from ..models import ToolSchema
from ..registry import ToolRegistry
from .filesystem import (
    FileEditingTools,
    PathTraversalError,
    PatchConflictError,
    register_file_editing_tools,
)
from .git import GitTools, is_git_repo, register_git_tools
from .image import (
    ImageTooLargeError,
    ImageTools,
    UnsupportedImageTypeError,
    register_image_tools,
)
from .search import SearchTools, register_search_tools
from .shell import (
    CommandRunner,
    CommandTimeoutError,
    PathEscapesSandboxError,
    register_command_tool,
)
from .web import WebFetcher, WebFetchError, register_web_tools

__all__ = [
    "CommandRunner",
    "CommandTimeoutError",
    "FileEditingTools",
    "GitTools",
    "ImageTooLargeError",
    "ImageTools",
    "PathEscapesSandboxError",
    "PathTraversalError",
    "PatchConflictError",
    "SearchTools",
    "UnsupportedImageTypeError",
    "WebFetchError",
    "WebFetcher",
    "is_git_repo",
    "register_command_tool",
    "register_default_tools",
    "register_file_editing_tools",
    "register_git_tools",
    "register_image_tools",
    "register_read_only_tools",
    "register_search_tools",
    "register_web_tools",
]


def register_default_tools(
    registry: ToolRegistry,
    project_root: Union[str, Path],
    *,
    default_timeout: float = 30.0,
    confine_command_paths: bool = False,
    search_max_results: int = 200,
    web_timeout: float = 15.0,
    max_image_bytes: int = 5_000_000,
    replace: bool = False,
    git_mutating: bool = True,
) -> tuple[
    FileEditingTools, CommandRunner, SearchTools, WebFetcher, ImageTools, Optional[GitTools]
]:
    """Register read_file, write_file, apply_patch, run_command, glob_files,
    search_text, web_fetch, read_image, and — if ``project_root`` is a git
    repository — git_status/git_diff/git_log/git_add/git_commit/git_branch/
    git_push (and open_pull_request, if the ``gh`` CLI is available).

    Args:
        registry: Registry to register into.
        project_root: Directory every tool call is sandboxed to.
        default_timeout: Default timeout for ``run_command`` when a call
            doesn't supply one.
        confine_command_paths: Passed through to ``run_command`` as
            :class:`~agentmeshai.tools.shell.CommandRunner`'s
            ``confine_paths`` — see its docstring. ``read_file``/
            ``write_file``/``apply_patch`` already refuse a path outside
            ``project_root`` unconditionally (:class:`PathTraversalError`);
            this is the same guarantee for ``run_command``'s free-form
            arguments, opt-in because it is a heuristic over shell-word-
            split tokens rather than a single well-typed path parameter.
        search_max_results: Passed through to ``glob_files``/
            ``search_text`` as :class:`SearchTools`'s ``max_results``.
        web_timeout: Passed through to ``web_fetch`` as
            :class:`~agentmeshai.tools.web.WebFetcher`'s ``timeout``.
        max_image_bytes: Passed through to ``read_image`` as
            :class:`~agentmeshai.tools.image.ImageTools`'s
            ``max_image_bytes``.
        replace: Passed through to each ``registry.register`` call.
        git_mutating: Passed through to ``register_git_tools`` as
            ``mutating`` — ``False`` registers only the read-only
            ``git_status``/``git_diff``/``git_log`` and leaves out
            ``git_add``/``git_commit``/``git_branch``/``git_push``/
            ``open_pull_request`` entirely.

    Returns:
        The ``(FileEditingTools, CommandRunner, SearchTools, WebFetcher,
        ImageTools, Optional[GitTools])`` instances backing the registered
        tools, so a caller (a test, or an agent factory that wants to share
        state across a run) can invoke them directly without going through
        the registry. The last element is ``None`` when ``project_root``
        isn't a git repository — see :func:`register_git_tools`.
    """
    files = register_file_editing_tools(registry, project_root, replace=replace)
    shell = register_command_tool(
        registry,
        project_root,
        default_timeout=default_timeout,
        confine_paths=confine_command_paths,
        replace=replace,
    )
    search = register_search_tools(
        registry, project_root, max_results=search_max_results, replace=replace
    )
    web = register_web_tools(registry, timeout=web_timeout, replace=replace)
    image = register_image_tools(
        registry, project_root, max_image_bytes=max_image_bytes, replace=replace
    )
    git = register_git_tools(
        registry, project_root, replace=replace, mutating=git_mutating
    )
    return files, shell, search, web, image, git


def register_read_only_tools(
    registry: ToolRegistry,
    project_root: Union[str, Path],
    *,
    search_max_results: int = 200,
) -> FileEditingTools:
    """Register only ``read_file``, ``glob_files``, and ``search_text`` —
    never ``write_file``/``apply_patch``/``run_command``, structurally,
    not just by instruction.

    Shared by `compy scan`'s read-only review nodes
    (:func:`~agentmeshai.scan_mode._read_only_registry`, a thin wrapper
    over this) and `compy do --plan`'s read-only planning phase
    (:mod:`agentmeshai.task_mode`) — anywhere an agent needs to explore a
    project without being able to change it.

    Args:
        registry: Registry to register into.
        project_root: Directory `read_file`/`glob_files`/`search_text` are
            sandboxed to.
        search_max_results: Passed through to `glob_files`/`search_text`
            as `SearchTools`'s `max_results`.

    Returns:
        The `FileEditingTools` instance backing `read_file`, in case a
        caller wants to invoke it directly without going through the
        registry.
    """
    files = FileEditingTools(project_root)
    registry.register(
        ToolSchema(
            name="read_file",
            description=(
                "Read a file's content, optionally restricted to a line range."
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
                        "Optional [start, end], 1-indexed and inclusive."
                    ),
                },
            },
            required=["path"],
        ),
        files.read_file,
    )
    register_search_tools(registry, project_root, max_results=search_max_results)
    return files
