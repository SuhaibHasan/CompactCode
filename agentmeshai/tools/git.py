"""Git awareness and a small, safe git workflow.

``git_status``, ``git_diff``, ``git_log``, ``git_add``, ``git_commit``,
``git_branch``, ``git_push``, and — only when the ``gh`` CLI is
installed and the repository has a GitHub remote — ``open_pull_request``.

Deliberately not a raw passthrough to ``git``/``gh`` via ``run_command``:
a curated set of structured operations, the same reason ``apply_patch``
isn't just "run ``patch`` via shell." No ``reset --hard``, no
``clean -f``, no ``push --force`` — none of them even exposed as a
parameter, so there's no flag to misuse. ``git_push`` (and
``open_pull_request``, when available) are the only two gated by
default: pushing to a remote, or opening a pull request, is visible to
others and hard to reverse — the same distinction ``apply_patch``'s own
approval gate draws against ``read_file``/``write_file``.

Registration is conditional: `register_git_tools` registers nothing at
all — not even the read-only ones — when `project_root` isn't inside a
git repository, so a non-git project's tool list never carries git
tools that would just fail with "not a git repository" every time.
That's this module's actual answer to "the agent doesn't know it's in a
git repo": if it is one, the tools are simply there; if it isn't, they
aren't offered at all.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any, Optional, Union

from ..models import ToolSchema
from ..registry import ToolRegistry

__all__ = [
    "DEFAULT_MAX_OUTPUT_CHARS",
    "GitTools",
    "is_git_repo",
    "register_git_tools",
]

#: Output over this many characters (a large diff, mainly) is truncated
#: before being returned — the same stopgap `run_command`'s own output
#: cap is, ahead of the context optimizer compressing it properly.
DEFAULT_MAX_OUTPUT_CHARS = 20_000

#: Field separator for `git log`'s custom format — a byte no ordinary
#: commit message contains, so splitting on it is safe.
_LOG_FIELD_SEP = "\x1f"


def is_git_repo(project_root: Union[str, Path]) -> bool:
    """Whether `project_root` is inside a git working tree.

    Never raises — a missing `git` binary, a timeout, or any other
    failure is just "no," the same as a directory that plainly isn't a
    repo.
    """
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--is-inside-work-tree"],
            cwd=project_root,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return result.returncode == 0 and result.stdout.strip() == "true"


def _truncate(text: str, max_chars: int) -> tuple[str, bool]:
    if len(text) <= max_chars:
        return text, False
    cut = len(text) - max_chars
    return text[:max_chars] + f"\n... [truncated {cut} characters]", True


#: Prefix git uses in place of a branch name on `git status`'s branch
#: line for a brand-new repository with no commits yet — e.g.
#: ``"## No commits yet on master"`` — distinct from the ordinary
#: ``"## <branch>"`` / ``"## <branch>...<upstream> [...]"`` shape.
_NO_COMMITS_YET_PREFIX = "No commits yet on "


def _parse_branch_line(line: str) -> str:
    """The current branch name from `git status --porcelain=v1 -b`'s
    first line. Four shapes: ``"## main...origin/main [ahead 1]"``,
    ``"## main"``, ``"## HEAD (no branch)"`` (detached HEAD), and
    ``"## No commits yet on master"`` (a fresh repository, no commits
    yet — naively splitting this on whitespace would misread "No" as
    the branch name, so it's matched explicitly first)."""
    content = line[3:] if line.startswith("## ") else line.lstrip("#").strip()
    if content.startswith(_NO_COMMITS_YET_PREFIX):
        return content[len(_NO_COMMITS_YET_PREFIX) :].strip()
    if content.startswith("HEAD"):
        return "HEAD"
    branch = content.split("...")[0].split(" ")[0]
    return branch or "HEAD"


class GitTools:
    """A small, safe git workflow, sandboxed to a repository.

    Every method returns a plain dict shaped like ``{"success": bool,
    ...}`` for an outcome that depends on the git (or `gh`) command's
    own exit code — an ordinary result to react to, the same convention
    `run_command`'s nonzero exit code follows, never an exception. Only
    an obviously-wrong call (an empty path list, an empty message) raises
    `ValueError`, before any command even runs.

    Attributes:
        project_root: Directory every git/`gh` call runs in. Git itself
            isn't confinable to a subdirectory the way file tools are —
            `git status`/`git diff` reflect the *whole* repository's
            state, with paths relative to this directory, regardless of
            whether it's the repository's own top level or a
            subdirectory of a larger one.
        max_output_chars: Cap applied to `git_diff`'s output.
        pr_tool_available: Whether `open_pull_request` can actually work
            — the `gh` CLI is installed and this repository has a
            GitHub remote named `origin`. Checked once, at construction.
    """

    def __init__(
        self,
        project_root: Union[str, Path],
        *,
        max_output_chars: int = DEFAULT_MAX_OUTPUT_CHARS,
    ) -> None:
        self.project_root = Path(project_root).resolve()
        self.max_output_chars = max_output_chars
        self.pr_tool_available = shutil.which("gh") is not None and self._has_github_remote()

    @property
    def gated_tool_names(self) -> list[str]:
        """Tool names this instance's caller should add to
        `AgentConfig.requires_approval_for` — `git_push` always,
        `open_pull_request` only when it's actually available."""
        names = ["git_push"]
        if self.pr_tool_available:
            names.append("open_pull_request")
        return names

    def _run_git(self, args: list[str], *, timeout: float = 30.0) -> subprocess.CompletedProcess:
        return subprocess.run(
            ["git", *args],
            cwd=self.project_root,
            capture_output=True,
            text=True,
            timeout=timeout,
        )

    def _has_github_remote(self) -> bool:
        try:
            result = subprocess.run(
                ["git", "remote", "get-url", "origin"],
                cwd=self.project_root,
                capture_output=True,
                text=True,
                timeout=5,
            )
        except (OSError, subprocess.TimeoutExpired):
            return False
        return result.returncode == 0 and "github.com" in result.stdout

    def git_status(self) -> dict[str, Any]:
        """Current branch, and every staged/unstaged/untracked path.

        Returns:
            ``{"success": True, "branch": str, "staged": [...],
            "unstaged": [...], "untracked": [...], "clean": bool}`` on
            success; ``{"success": False, "error": str}`` if `git
            status` itself failed. A conflicted (merge) path appears in
            both `staged` and `unstaged` — it genuinely straddles both,
            and this doesn't invent a third bucket for it.
        """
        result = self._run_git(["status", "--porcelain=v1", "--branch"])
        if result.returncode != 0:
            return {"success": False, "error": result.stderr.strip()}

        lines = result.stdout.splitlines()
        branch = _parse_branch_line(lines[0]) if lines else "HEAD"
        staged: list[str] = []
        unstaged: list[str] = []
        untracked: list[str] = []
        for line in lines[1:]:
            if not line:
                continue
            code, path = line[:2], line[3:]
            if code == "??":
                untracked.append(path)
                continue
            if code[0] not in (" ",):
                staged.append(path)
            if code[1] not in (" ",):
                unstaged.append(path)

        return {
            "success": True,
            "branch": branch,
            "staged": staged,
            "unstaged": unstaged,
            "untracked": untracked,
            "clean": not (staged or unstaged or untracked),
        }

    def git_diff(self, staged: bool = False, path: Optional[str] = None) -> dict[str, Any]:
        """The working-tree diff, or the staged one.

        Args:
            staged: `True` for `git diff --staged` (what `git_commit`
                would commit); `False` (the default) for the ordinary
                working-tree diff.
            path: Restrict to one file, relative to `project_root`.
                Omit for the whole repository.

        Returns:
            ``{"success": True, "diff": str, "truncated": bool}``, or
            ``{"success": False, "error": str}``.
        """
        args = ["diff"]
        if staged:
            args.append("--staged")
        if path:
            args += ["--", path]
        result = self._run_git(args)
        if result.returncode != 0:
            return {"success": False, "error": result.stderr.strip()}
        text, truncated = _truncate(result.stdout, self.max_output_chars)
        return {"success": True, "diff": text, "truncated": truncated}

    def git_log(self, max_count: int = 10) -> dict[str, Any]:
        """The most recent commits, newest first.

        Returns:
            ``{"success": True, "commits": [{"hash", "author", "date",
            "message"}, ...]}`` — `commits` is `[]` for a repository
            with no commits yet (not an error); or ``{"success": False,
            "error": str}`` for any other failure.
        """
        result = self._run_git(
            [
                "log",
                f"-n{max_count}",
                f"--pretty=format:%H{_LOG_FIELD_SEP}%an{_LOG_FIELD_SEP}%ad{_LOG_FIELD_SEP}%s",
                "--date=short",
            ]
        )
        if result.returncode != 0:
            if "does not have any commits yet" in result.stderr:
                return {"success": True, "commits": []}
            return {"success": False, "error": result.stderr.strip()}

        commits = []
        for line in result.stdout.splitlines():
            if not line:
                continue
            commit_hash, author, date, message = line.split(_LOG_FIELD_SEP, 3)
            commits.append(
                {"hash": commit_hash, "author": author, "date": date, "message": message}
            )
        return {"success": True, "commits": commits}

    def git_add(self, paths: list[str]) -> dict[str, Any]:
        """Stage the given paths — never "all," always explicit.

        Args:
            paths: Paths to stage, relative to `project_root`. Required
                and non-empty on purpose: staging everything by default
                is exactly the kind of surprise ("oops, committed
                everything") this tool is meant to avoid.

        Returns:
            ``{"success": True, "staged": paths}``, or
            ``{"success": False, "error": str}``.

        Raises:
            ValueError: If `paths` is empty.
        """
        if not paths:
            raise ValueError(
                "git_add requires at least one path -- refusing to guess "
                "what to stage."
            )
        result = self._run_git(["add", "--", *paths])
        if result.returncode != 0:
            return {"success": False, "error": result.stderr.strip()}
        return {"success": True, "staged": paths}

    def git_commit(self, message: str) -> dict[str, Any]:
        """Commit whatever is currently staged.

        Never stages anything itself — `git_add` first, deliberately a
        separate step, so staging and committing are both explicit.

        Returns:
            ``{"success": True, "hash": str, "message": str}``, or
            ``{"success": False, "error": str}`` — including when
            nothing is staged, reported as an ordinary result rather
            than creating an empty commit.

        Raises:
            ValueError: If `message` is empty or whitespace-only.
        """
        if not message.strip():
            raise ValueError("git_commit requires a non-empty message.")

        status = self.git_status()
        if status.get("success") and not status.get("staged"):
            return {
                "success": False,
                "error": (
                    "Nothing is staged -- git_add the specific files to "
                    "commit first. git_commit never stages anything on "
                    "its own."
                ),
            }

        result = self._run_git(["commit", "-m", message])
        if result.returncode != 0:
            return {"success": False, "error": result.stderr.strip()}
        commit_hash = self._run_git(["rev-parse", "HEAD"]).stdout.strip()
        return {"success": True, "hash": commit_hash, "message": message}

    def git_branch(self, name: str, *, create: bool = True) -> dict[str, Any]:
        """Create-and-switch-to, or just switch to, a branch.

        Args:
            name: Branch name.
            create: `True` (the default) for `git checkout -b <name>`;
                `False` to switch to an existing branch instead. Either
                way this is a plain `git checkout` under the hood — git
                itself already refuses to switch branches when doing so
                would discard uncommitted changes, so that safety isn't
                reimplemented here.

        Returns:
            ``{"success": True, "branch": name, "created": create}``, or
            ``{"success": False, "error": str}``.

        Raises:
            ValueError: If `name` is empty or whitespace-only.
        """
        if not name.strip():
            raise ValueError("git_branch requires a non-empty branch name.")
        args = ["checkout", "-b", name] if create else ["checkout", name]
        result = self._run_git(args)
        if result.returncode != 0:
            return {"success": False, "error": result.stderr.strip()}
        return {"success": True, "branch": name, "created": create}

    def git_push(
        self,
        remote: str = "origin",
        branch: Optional[str] = None,
        set_upstream: bool = True,
    ) -> dict[str, Any]:
        """Push a branch to a remote. Gated behind approval by default.

        Args:
            remote: Remote name.
            branch: Branch to push. Omit to push the current branch.
            set_upstream: Pass `-u` so a later plain `git push` from a
                human would track the same upstream — on by default
                since this is almost always what's wanted right after
                pushing a new branch for the first time.

        Returns:
            ``{"success": True, "remote": str, "branch": str, "output":
            str}``, or ``{"success": False, "error": str}``. Never
            passes `--force`/`--force-with-lease` — not exposed as a
            parameter at all, so a rejected (non-fast-forward) push is
            always reported as a failure, never silently forced.
        """
        if branch is None:
            status = self.git_status()
            branch = status.get("branch") if status.get("success") else None
            if not branch:
                return {
                    "success": False,
                    "error": "Could not determine the current branch to push.",
                }
        args = ["push"]
        if set_upstream:
            args.append("-u")
        args += [remote, branch]
        result = self._run_git(args, timeout=60.0)
        if result.returncode != 0:
            return {"success": False, "error": result.stderr.strip()}
        return {
            "success": True,
            "remote": remote,
            "branch": branch,
            "output": (result.stderr or result.stdout).strip(),
        }

    def open_pull_request(
        self, title: str, body: str = "", base: Optional[str] = None
    ) -> dict[str, Any]:
        """Open a pull request via the `gh` CLI. Gated behind approval.

        Args:
            title: PR title.
            body: PR description. Empty by default.
            base: Base branch to open the PR against. Omit to let `gh`
                use the repository's own default branch.

        Returns:
            ``{"success": True, "url": str}``, or ``{"success": False,
            "error": str}`` — including when `gh` isn't installed or
            this repository has no GitHub remote (`pr_tool_available`
            is `False`); this tool is only ever *registered* when that
            is already known to be `True`, but it stays honest about it
            here too rather than assuming.

        Raises:
            ValueError: If `title` is empty or whitespace-only.
        """
        if not title.strip():
            raise ValueError("open_pull_request requires a non-empty title.")
        if not self.pr_tool_available:
            return {
                "success": False,
                "error": (
                    "The `gh` CLI is not installed, or this repository has "
                    "no GitHub remote -- open_pull_request is unavailable."
                ),
            }
        args = ["pr", "create", "--title", title, "--body", body]
        if base:
            args += ["--base", base]
        try:
            result = subprocess.run(
                ["gh", *args],
                cwd=self.project_root,
                capture_output=True,
                text=True,
                timeout=30,
            )
        except subprocess.TimeoutExpired:
            return {"success": False, "error": "gh pr create timed out."}
        if result.returncode != 0:
            return {"success": False, "error": result.stderr.strip()}
        return {"success": True, "url": result.stdout.strip()}


def register_git_tools(
    registry: ToolRegistry,
    project_root: Union[str, Path],
    *,
    max_output_chars: int = DEFAULT_MAX_OUTPUT_CHARS,
    replace: bool = False,
    mutating: bool = True,
) -> Optional[GitTools]:
    """Register every git tool on `registry` — nothing at all if
    `project_root` isn't a git repository.

    Args:
        registry: Registry to register into.
        project_root: Directory to check and, if it's a repo, sandbox
            every git/`gh` call to.
        max_output_chars: Passed through to `GitTools` as
            `max_output_chars`.
        replace: Passed through to `registry.register`.
        mutating: When `False`, only the three read-only tools
            (`git_status`/`git_diff`/`git_log`) are registered —
            `git_add`/`git_commit`/`git_branch`/`git_push`/
            `open_pull_request` are left out entirely, not merely
            gated. Used by `compy fix --open-pr` (see `fix_mode.py`):
            when a branch/commit/push/PR will be created automatically
            once every finding in a run is fixed, a per-finding agent
            simply has no tool it could use to commit or push on its
            own — structurally, the same reason `git_push` itself has
            no `--force` parameter, rather than relying on a prompt
            asking it not to.

    Returns:
        The `GitTools` instance backing the registered tools, or `None`
        if `project_root` isn't inside a git repository — in which case
        nothing was registered at all.
    """
    if not is_git_repo(project_root):
        return None

    tools = GitTools(project_root, max_output_chars=max_output_chars)

    registry.register(
        ToolSchema(
            name="git_status",
            description=(
                "Current git branch, and every staged/unstaged/untracked "
                "file. Read-only. Check this before deciding what to "
                "stage or commit."
            ),
            params={},
            required=[],
        ),
        tools.git_status,
        replace=replace,
    )
    registry.register(
        ToolSchema(
            name="git_diff",
            description=(
                "The working-tree diff (or, with staged=true, the "
                "staged diff — what git_commit would commit). Read-only."
            ),
            params={
                "staged": {
                    "type": "boolean",
                    "description": "Show the staged diff instead of the working-tree one. Defaults to false.",
                },
                "path": {
                    "type": "string",
                    "description": "Restrict to one file, relative to the project root. Omit for the whole repository.",
                },
            },
            required=[],
        ),
        tools.git_diff,
        replace=replace,
    )
    registry.register(
        ToolSchema(
            name="git_log",
            description="The most recent commits, newest first. Read-only.",
            params={
                "max_count": {
                    "type": "integer",
                    "description": "How many commits to return. Defaults to 10.",
                },
            },
            required=[],
        ),
        tools.git_log,
        replace=replace,
    )
    if mutating:
        registry.register(
            ToolSchema(
                name="git_add",
                description=(
                    "Stage specific files for commit. Always pass the exact "
                    "files to stage — there is no 'stage everything.'"
                ),
                params={
                    "paths": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Paths to stage, relative to the project root.",
                    },
                },
                required=["paths"],
            ),
            tools.git_add,
            replace=replace,
        )
        registry.register(
            ToolSchema(
                name="git_commit",
                description=(
                    "Commit whatever is currently staged (via git_add). "
                    "Never stages anything itself."
                ),
                params={
                    "message": {
                        "type": "string",
                        "description": "Commit message.",
                    },
                },
                required=["message"],
            ),
            tools.git_commit,
            replace=replace,
        )
        registry.register(
            ToolSchema(
                name="git_branch",
                description=(
                    "Create and switch to a new branch (create=true, the "
                    "default), or switch to an existing one (create=false)."
                ),
                params={
                    "name": {
                        "type": "string",
                        "description": "Branch name.",
                    },
                    "create": {
                        "type": "boolean",
                        "description": "Create the branch (default true) rather than switching to an existing one.",
                    },
                },
                required=["name"],
            ),
            tools.git_branch,
            replace=replace,
        )
        registry.register(
            ToolSchema(
                name="git_push",
                description=(
                    "Push a branch to a remote (default: the current branch, "
                    "to 'origin'). Never forces — a rejected push is reported "
                    "as a failure, not retried with --force."
                ),
                params={
                    "remote": {
                        "type": "string",
                        "description": "Remote name. Defaults to 'origin'.",
                    },
                    "branch": {
                        "type": "string",
                        "description": "Branch to push. Omit to push the current branch.",
                    },
                    "set_upstream": {
                        "type": "boolean",
                        "description": "Set this as the branch's upstream (git push -u). Defaults to true.",
                    },
                },
                required=[],
            ),
            tools.git_push,
            replace=replace,
        )
        if tools.pr_tool_available:
            registry.register(
                ToolSchema(
                    name="open_pull_request",
                    description=(
                        "Open a pull request for the current branch via the "
                        "gh CLI. Push the branch first (git_push) — this "
                        "does not push for you."
                    ),
                    params={
                        "title": {
                            "type": "string",
                            "description": "Pull request title.",
                        },
                        "body": {
                            "type": "string",
                            "description": "Pull request description. Defaults to empty.",
                        },
                        "base": {
                            "type": "string",
                            "description": "Base branch to open the PR against. Omit to use the repository's default branch.",
                        },
                    },
                    required=["title"],
                ),
                tools.open_pull_request,
                replace=replace,
            )

    return tools
