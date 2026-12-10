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

__all__ = [
    "CommandRunner",
    "CommandTimeoutError",
    "PathEscapesSandboxError",
    "register_command_tool",
]

#: Output over this many characters, per stream, is truncated before being
#: returned.
DEFAULT_MAX_OUTPUT_CHARS = 20_000


class CommandTimeoutError(TimeoutError):
    """Raised when a command exceeds its allotted wall-clock time."""


class PathEscapesSandboxError(ValueError):
    """Raised, with ``confine_paths=True``, when an argument names a path
    outside the sandboxed project root.

    Only raised when :attr:`CommandRunner.confine_paths` is enabled — see
    its docstring for exactly which arguments are checked and why this is
    opt-in rather than the default.
    """


class CommandRunner:
    """Runs shell commands with their cwd sandboxed to the project root.

    Not a container or chroot: by default, this only fixes the working
    directory a command runs in, so a command that names an absolute path
    outside the project root is not blocked at this layer. Pass
    ``confine_paths=True`` to add a check on top — see its own docstring
    for exactly what it does and does not catch.

    Attributes:
        project_root: Directory every command runs in.
        default_timeout: Timeout applied when a call doesn't supply one.
        max_output_chars: Cap applied to stdout and stderr independently.
        confine_paths: Whether path-shaped arguments are checked against
            the project root before the command runs.
    """

    def __init__(
        self,
        project_root: Union[str, Path],
        *,
        default_timeout: float = 30.0,
        max_output_chars: int = DEFAULT_MAX_OUTPUT_CHARS,
        confine_paths: bool = False,
    ) -> None:
        """Create a runner sandboxed to ``project_root``.

        Args:
            project_root: Directory every command's cwd is set to.
            default_timeout: Seconds allowed when a call doesn't supply
                its own ``timeout``.
            max_output_chars: Cap applied to stdout and stderr,
                independently, before either is returned.
            confine_paths: When ``True``, every argument that looks like a
                path (contains a path separator, or is exactly ``.``/
                ``..``) is resolved against ``project_root`` and the call
                is refused with :class:`PathEscapesSandboxError` if any
                one resolves outside it — including the command name
                itself, so an absolute-path executable outside the
                sandbox (``/bin/sh``, a system Python) is refused just
                like a data argument would be. Off by default: this is a
                heuristic over shell-word-split tokens, not real
                filesystem mediation, and it can reject a legitimate
                absolute path (or a path embedded in a single
                ``--flag=/some/path`` token, which this does not parse
                out) along with a malicious one. A bare word with no
                separator (a flag, a test name, a pytest ``-k``
                expression) is never treated as a path and is always
                left alone.
        """
        self.project_root = Path(project_root).resolve()
        self.default_timeout = default_timeout
        self.max_output_chars = max_output_chars
        self.confine_paths = confine_paths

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
            PathEscapesSandboxError: If :attr:`confine_paths` is enabled
                and a path-shaped argument resolves outside
                :attr:`project_root`. Raised before the command ever
                runs.
        """
        effective_timeout = self.default_timeout if timeout is None else timeout
        args = shlex.split(cmd)

        if self.confine_paths:
            self._check_confinement(cmd, args)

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

    def _check_confinement(self, cmd: str, args: list[str]) -> None:
        """Refuse ``cmd`` if any path-shaped argument escapes the sandbox."""
        for token in args:
            if not _looks_like_path(token):
                continue
            candidate = Path(token)
            resolved = (
                candidate.resolve()
                if candidate.is_absolute()
                else (self.project_root / candidate).resolve()
            )
            try:
                resolved.relative_to(self.project_root)
            except ValueError:
                raise PathEscapesSandboxError(
                    f"Refusing to run {cmd!r}: argument {token!r} resolves "
                    f"to {resolved}, outside the sandboxed project root "
                    f"{self.project_root}. Disable confine_paths to allow "
                    f"this, if it is genuinely intended."
                ) from None

    def _truncate(self, text: str) -> tuple[str, bool]:
        """Cap ``text`` to :attr:`max_output_chars`, noting if it was cut."""
        if len(text) <= self.max_output_chars:
            return text, False
        cut = len(text) - self.max_output_chars
        return (
            text[: self.max_output_chars] + f"\n... [truncated {cut} characters]",
            True,
        )


def _looks_like_path(token: str) -> bool:
    """Report whether a shell-word-split argument looks like a filesystem
    path, for :meth:`CommandRunner._check_confinement`.

    Deliberately conservative: a bare word with no path separator (a
    flag, a test name, a ``-k`` expression) is never treated as a path,
    since blindly checking every token would refuse legitimate arguments
    that never touch the filesystem. This means a path embedded inside a
    single token (``--flag=/etc/passwd``) is not caught — a known gap of
    the heuristic, not an oversight.
    """
    return "/" in token or "\\" in token or token in (".", "..")


def register_command_tool(
    registry: ToolRegistry,
    project_root: Union[str, Path],
    *,
    default_timeout: float = 30.0,
    confine_paths: bool = False,
    replace: bool = False,
) -> CommandRunner:
    """Register run_command on ``registry``.

    Args:
        registry: Registry to register into.
        project_root: Directory every command's cwd is set to.
        default_timeout: Seconds allowed when a call doesn't supply its
            own ``timeout``.
        confine_paths: Passed through to :class:`CommandRunner` — see its
            docstring for exactly what it checks and its known gaps.
        replace: Passed through to ``registry.register``.

    Returns:
        The :class:`CommandRunner` instance backing the registered tool.
    """
    runner = CommandRunner(
        project_root, default_timeout=default_timeout, confine_paths=confine_paths
    )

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
