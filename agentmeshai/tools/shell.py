"""Sandboxed command execution: run_command.

Used to run tests and linters from within an agent run. Output is
truncated before being returned — a stopgap until the context optimizer
(a later build step) compresses tool output properly instead of just
capping its length.
"""

from __future__ import annotations

import shlex
import subprocess
from pathlib import Path
from typing import Optional, Union

from ..models import ToolSchema
from ..registry import ToolRegistry

__all__ = ["CommandRunner", "CommandTimeoutError", "register_command_tool"]

#: Output over this many characters, per stream, is truncated before being
#: returned.
DEFAULT_MAX_OUTPUT_CHARS = 20_000


class CommandTimeoutError(TimeoutError):
    """Raised when a command exceeds its allotted wall-clock time."""


class CommandRunner:
    """Runs shell commands with their cwd sandboxed to the project root.

    Not a container or chroot: this only fixes the working directory a
    command runs in, so a command that names an absolute path outside the
    project root is not blocked at this layer.

    Attributes:
        project_root: Directory every command runs in.
        default_timeout: Timeout applied when a call doesn't supply one.
        max_output_chars: Cap applied to stdout and stderr independently.
    """

    def __init__(
        self,
        project_root: Union[str, Path],
        *,
        default_timeout: float = 30.0,
        max_output_chars: int = DEFAULT_MAX_OUTPUT_CHARS,
    ) -> None:
        """Create a runner sandboxed to ``project_root``.

        Args:
            project_root: Directory every command's cwd is set to.
            default_timeout: Seconds allowed when a call doesn't supply
                its own ``timeout``.
            max_output_chars: Cap applied to stdout and stderr,
                independently, before either is returned.
        """
        self.project_root = Path(project_root).resolve()
        self.default_timeout = default_timeout
        self.max_output_chars = max_output_chars

    def run_command(
        self, cmd: str, timeout: Optional[float] = None
    ) -> dict[str, object]:
        """Run ``cmd`` in the project root and capture its output.

        Args:
            cmd: The command line to run (e.g. ``"pytest -q"``), parsed
                with shell-like word splitting rather than a real shell —
                no ``&&``, pipes, or redirection.
            timeout: Seconds to allow before the command is killed.
                Defaults to :attr:`default_timeout`.

        Returns:
            A dict with ``returncode``, ``stdout``, ``stderr`` (each
            independently truncated to :attr:`max_output_chars`, with a
            trailing marker noting how much was cut), and
            ``stdout_truncated``/``stderr_truncated`` booleans.

        Raises:
            CommandTimeoutError: If the command doesn't finish within the
                timeout. The process is killed rather than left running.
        """
        effective_timeout = self.default_timeout if timeout is None else timeout
        args = shlex.split(cmd)

        try:
            completed = subprocess.run(
                args,
                cwd=self.project_root,
                capture_output=True,
                text=True,
                timeout=effective_timeout,
            )
        except subprocess.TimeoutExpired as exc:
            raise CommandTimeoutError(
                f"Command {cmd!r} did not finish within "
                f"{effective_timeout}s and was killed."
            ) from exc

        stdout, stdout_truncated = self._truncate(completed.stdout or "")
        stderr, stderr_truncated = self._truncate(completed.stderr or "")

        return {
            "returncode": completed.returncode,
            "stdout": stdout,
            "stderr": stderr,
            "stdout_truncated": stdout_truncated,
            "stderr_truncated": stderr_truncated,
        }

    def _truncate(self, text: str) -> tuple[str, bool]:
        """Cap ``text`` to :attr:`max_output_chars`, noting if it was cut."""
        if len(text) <= self.max_output_chars:
            return text, False
        cut = len(text) - self.max_output_chars
        return (
            text[: self.max_output_chars] + f"\n... [truncated {cut} characters]",
            True,
        )


def register_command_tool(
    registry: ToolRegistry,
    project_root: Union[str, Path],
    *,
    default_timeout: float = 30.0,
    replace: bool = False,
) -> CommandRunner:
    """Register run_command on ``registry``.

    Args:
        registry: Registry to register into.
        project_root: Directory every command's cwd is set to.
        default_timeout: Seconds allowed when a call doesn't supply its
            own ``timeout``.
        replace: Passed through to ``registry.register``.

    Returns:
        The :class:`CommandRunner` instance backing the registered tool.
    """
    runner = CommandRunner(project_root, default_timeout=default_timeout)

    registry.register(
        ToolSchema(
            name="run_command",
            description=(
                "Run a test or linter command in the project directory "
                "and capture its output. Not a real shell: no pipes, "
                "redirection, or command chaining."
            ),
            params={
                "cmd": {
                    "type": "string",
                    "description": "The command line to run, e.g. 'pytest -q'.",
                },
                "timeout": {
                    "type": "number",
                    "description": "Seconds to allow before the command is killed.",
                },
            },
            required=["cmd"],
        ),
        runner.run_command,
        replace=replace,
    )

    return runner
