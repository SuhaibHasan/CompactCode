"""File-editing and shell tools for the coding-agent build (Step 1).

These are ordinary tools registered through the same
:class:`~agentmeshai.registry.ToolRegistry` as any other tool — nothing
about the agent loop, executor, cache, or approval gate needed to change to
add them. A tool named here can be listed in
:attr:`~agentmeshai.models.AgentConfig.requires_approval_for` to run
through the existing approval gate with no further wiring.
"""

from __future__ import annotations

from pathlib import Path
from typing import Union

from ..registry import ToolRegistry
from .filesystem import (
    FileEditingTools,
    PathTraversalError,
    PatchConflictError,
    register_file_editing_tools,
)
from .shell import CommandRunner, CommandTimeoutError, register_command_tool

__all__ = [
    "CommandRunner",
    "CommandTimeoutError",
    "FileEditingTools",
    "PathTraversalError",
    "PatchConflictError",
    "register_command_tool",
    "register_default_tools",
    "register_file_editing_tools",
]


def register_default_tools(
    registry: ToolRegistry,
    project_root: Union[str, Path],
    *,
    default_timeout: float = 30.0,
    replace: bool = False,
) -> tuple[FileEditingTools, CommandRunner]:
    """Register read_file, write_file, apply_patch, and run_command.

    Args:
        registry: Registry to register into.
        project_root: Directory every tool call is sandboxed to.
        default_timeout: Default timeout for ``run_command`` when a call
            doesn't supply one.
        replace: Passed through to each ``registry.register`` call.

    Returns:
        The ``(FileEditingTools, CommandRunner)`` instances backing the
        registered tools, so a caller (a test, or an agent factory that
        wants to share state across a run) can invoke them directly
        without going through the registry.
    """
    files = register_file_editing_tools(registry, project_root, replace=replace)
    shell = register_command_tool(
        registry, project_root, default_timeout=default_timeout, replace=replace
    )
    return files, shell
