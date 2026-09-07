# Tools — `agentmeshai.tools`

The first capability built *on* the framework rather than part of it:
`read_file`, `write_file`, `apply_patch`, and `run_command`, registered
through the ordinary [`ToolRegistry`](registry.md) — nothing about the
[agent loop](agent.md), executor, cache, or [approval gate](guardrails.md)
needed to change to add them.

## Registering them

```python
from agentmeshai.registry import ToolRegistry
from agentmeshai.tools import register_default_tools

registry = ToolRegistry()
files, shell = register_default_tools(registry, project_root="/path/to/project")
```

`register_default_tools` registers all four tools and returns the two
objects backing them (`FileEditingTools`, `CommandRunner`), in case a
caller wants to invoke a tool directly — or inspect its state — without
going through the registry.

To gate a mutating tool behind human approval, list it in
[`AgentConfig.requires_approval_for`](agent.md) exactly as any other tool:

```python
AgentConfig(
    ...,
    requires_approval_for=["write_file", "apply_patch"],
)
```

## `read_file(path, line_range=None)`

Reads a file's content, or a 1-indexed inclusive `[start, end]` slice of
its lines. Recording the file's hash is a side effect of every call — it
becomes `apply_patch`'s conflict-detection baseline for that path.

## `write_file(path, content)`

Full overwrite; creates missing parent directories. Refuses to write
outside the project root (`PathTraversalError`).

## `apply_patch(path, diff)`

Applies a unified-diff patch (as produced by `difflib.unified_diff` or
`git diff`) with no fuzzy matching — every hunk's context and removed
lines must match the file exactly at the position the diff claims.

Before touching the file, it checks two things and refuses
(`PatchConflictError`, file left untouched) rather than guessing if either
fails:

1. **The file must have been read in this run.** `apply_patch` has no
   baseline to check against otherwise.
2. **The file's current content must hash-match** what `read_file` (or a
   prior `apply_patch`/`write_file`) last saw. A mismatch means the file
   changed — by another tool call, another agent, or something outside
   the run entirely — since this run last looked at it.

A successful patch updates the baseline to the patched content, so a
second patch can follow without re-reading the file first.

## `run_command(cmd, timeout=None)`

Runs a command with its working directory sandboxed to the project root,
enforcing a timeout (`CommandTimeoutError` on expiry) and capturing
stdout/stderr independently. `cmd` is parsed with shell-like word
splitting, not passed to a real shell — no pipes, redirection, or
chaining. Each stream is truncated past `max_output_chars` (default
20,000) with a trailing marker noting how much was cut; this is a
stopgap pending the context optimizer (a later build step) that will
compress tool output properly instead of just capping its length.

Not a container or chroot: by default, a command naming an absolute path
outside the project root is not blocked at this layer — only `cwd` is
confined. Pass `confine_paths=True` to `CommandRunner`/
`register_command_tool`/`register_default_tools` (or `--confine-command-
paths` on `agent do`/`agent fix`/`agent chat`) for a check on top: every
argument that looks like a path (contains a separator, or is `.`/`..`) —
including the command name itself — is resolved against the project root
and the whole call is refused (`PathEscapesSandboxError`) if any one
resolves outside it. Off by default, because it is a heuristic over
shell-word-split tokens rather than real filesystem mediation: it can
reject a legitimate absolute-path invocation (a system Python, say) along
with a malicious one, and it does not parse a path embedded inside a
single `--flag=/some/path` token. A bare word with no separator (a flag,
a test name, a `-k` expression) is never treated as a path and is always
left alone. This is the same conceptual guarantee `read_file`/
`write_file`/`apply_patch` already provide unconditionally via
`PathTraversalError` — applied here to `run_command`'s free-form argv
instead of a single well-typed path parameter, which is also exactly why
it can't be as precise or as safe a default.

## Known limitations

- **The result cache doesn't know these tools mutate the filesystem.**
  Every non-gated tool call is cached by name and arguments in
  [`ToolCache`](registry.md) — including `read_file` and `run_command`. A
  repeated `read_file` on the same path with the same `line_range` can
  return a cached, stale result if the file changed via another tool call
  in between, within the cache's TTL. `apply_patch` and `write_file` don't
  rely on the cache for their own conflict detection (that's the
  independent hash check above), but this is still worth knowing before
  relying on `read_file` to always reflect the current file.
- Not evaluated against real model-generated patches at scale yet — the
  unified-diff applier here has no fuzzy/offset matching, so a patch whose
  line numbers or context drift even slightly from an exact match fails
  rather than being coerced into applying.
