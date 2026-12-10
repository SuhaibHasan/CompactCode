# Tools — `agentmeshai.tools`

The first capability built *on* the framework rather than part of it:
`read_file`, `write_file`, `apply_patch`, `glob_files`, `search_text`,
`run_command`, `web_fetch`, `read_image`, and (in a git repository) a
small set of git tools — see [below](#git-tools) — registered through the
ordinary [`ToolRegistry`](registry.md) — nothing about the
[agent loop](agent.md), executor, cache, or
[approval gate](guardrails.md) needed to change to add them.

## Registering them

```python
from agentmeshai.registry import ToolRegistry
from agentmeshai.tools import register_default_tools

registry = ToolRegistry()
files, shell, search, web, image, git = register_default_tools(registry, project_root="/path/to/project")
```

`register_default_tools` registers every tool that applies and returns
the six objects backing them (`FileEditingTools`, `CommandRunner`,
`SearchTools`, `WebFetcher`, `ImageTools`, and `Optional[GitTools]`), in
case a caller wants to invoke a tool directly — or inspect its state —
without going through the registry. `git` comes back `None` for a
project that isn't a git repository — see [below](#git-tools).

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

## `glob_files(pattern, path=".")` / `search_text(pattern, path=".", file_pattern=None, case_sensitive=True)`

Fast, read-only codebase search, sandboxed to the project root exactly
like the file-editing tools (`PathTraversalError` on escape,
`FileNotFoundError` if `path` doesn't exist). Both exist so an agent (and
scan mode — see below) doesn't have to shell out to `find`/`grep` through
`run_command` for the two most common exploration operations: finding a
file by name, and finding a piece of text across files.

`glob_files` finds files whose path (relative to `path`) matches a
shell-style wildcard (`fnmatch`, not a real shell glob) — `pattern` is
matched with `*` allowed to cross directory separators, so `"*.py"` and
`"**/*.py"` behave identically here; `"src/*.ts"` matches only directly
under `src/`. `search_text` searches file contents for a regular
expression, applied per line via `re.search`, optionally restricted to
files matching `file_pattern` (same matching rule).

Both automatically prune common build/VCS directories while walking —
`.git`, `__pycache__`, `.venv`/`venv`/`env`, `node_modules`,
`.pytest_cache`, `.mypy_cache`, `.ruff_cache`, `.tox`, `.eggs`, `dist`,
`build` — so a real project's dependency directories never slow down or
pollute a search. Results are capped (`max_results`, default 200) and
report `truncated: true` rather than silently dropping matches past the
cap, the same convention `run_command`'s output truncation uses.
`search_text` also reports (never silently skips) `files_skipped_binary`
(couldn't decode as UTF-8) and `files_skipped_large` (over
`max_file_size_bytes`, default 2MB) so a caller can tell "nothing matched"
apart from "some files were never actually searched."

Scan mode's otherwise read_file-only registry (see [`scan-mode.md`](scan-mode.md))
registers both of these too — they're read-only by construction, so they
fit its "cannot modify anything" invariant exactly. `web_fetch` (below)
is not registered there, despite being read-only too — a deliberate
scope boundary, not an oversight; see its own section.

### `register_read_only_tools(registry, project_root)`

The shared helper behind that: registers exactly `read_file`/`glob_files`/
`search_text` — never `write_file`/`apply_patch`/`run_command` — on an
otherwise-empty registry. `scan_mode._read_only_registry` is a two-line
wrapper over this, and so is [`compy do --plan`](task-mode.md#planning---plan)'s
read-only planning phase: anywhere an agent needs to explore a project
without being able to change it, this is the one implementation both
reuse rather than each registering the same three tools by hand.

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
paths` on `compy do`/`compy fix`/`compy chat`) for a check on top: every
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

## `web_fetch(url)`

Fetches a URL and returns its content as plain text — HTML is stripped
to readable text (tags, `<script>`/`<style>` content included, removed),
other text-like content types (`application/json`, `application/xml`,
anything `text/*`) are decoded as-is, and anything else becomes a
placeholder string (`"[non-text content, content-type: ...]"`) rather
than binary garbage fed to the model — the same reason an MCP tool's
non-text content becomes one (see [`mcp.md`](mcp.md)). Built on
`urllib.request`/`html.parser` only — no new dependency for one tool,
matching this repo's own stance on that (see the top-level README's
"Why agentmeshai as the foundation").

Unlike every other tool here, a URL is not sandboxed to the project
root — it can't be, by nature. What `web_fetch` does instead is a basic
SSRF guard: only `http`/`https` schemes are allowed, and the host must
resolve *exclusively* to public addresses — refusing, for one concrete
example, a URL pointing at a cloud metadata endpoint
(`169.254.169.254`) or the machine's own loopback interface
(`WebFetchError`, raised before any request is made). The same check
runs again on every redirect hop a call follows, so a server can't
sidestep the guard by redirecting somewhere disallowed after an
initially-permitted URL. This is not a complete SSRF defense — DNS can
still change between the check and the actual connection, a TOCTOU gap
inherent to checking a hostname rather than pinning a resolved address
— but it closes the common case cheaply, with no new dependency.

An ordinary HTTP-level outcome (a 404, a redirect, a slow response) is
never raised — it comes back as an ordinary result (`status_code`,
`content`, `truncated`), the same convention `run_command`'s nonzero
exit code follows. Only a connection that never produced a response at
all (a timeout, a DNS failure, a connection refused) sets `error`
instead, with `status_code`/`final_url` both `None`.

`web_fetch` is **not gated behind approval by default**, for the same
reason `run_command` isn't: `run_command` can already reach the network
today (`curl ...`), so this tool introduces no new capability class,
just a structured, truncated, read-only way to do part of what a shell
command already could. Registered by `register_default_tools` — wired
into `compy do`, `compy fix`, and `compy chat` the same as every other
default tool; not into `compy scan`'s own read-only registry (see
above).

## `read_image(path)`

Reads an image file — a screenshot, a diagram, a UI mockup checked into
the repo — and returns it as the one tool result in this repository
that isn't text: `{"type": "image", "media_type": "image/...", "data":
"<base64>"}`, recognized by [the agent loop](agent.md#tool-results-text-or-an-image)
and rendered as a real `image` content block the model actually looks
at, instead of a wall of stringified base64. Sandboxed to the project
root exactly like `read_file` (`PathTraversalError` on escape,
`FileNotFoundError` if `path` doesn't exist).

Supports `jpg`/`jpeg`, `png`, `gif` (first frame only — animations
aren't supported), and `webp` — everything the Messages API's `image`
content block accepts — refusing any other extension
(`UnsupportedImageTypeError`). Refuses a file over `max_image_bytes`
(default 5MB, `ImageTooLargeError`) before reading it into memory at
all: the API's own hard ceiling is 10MB *base64-encoded* per image, and
base64 expands raw bytes by roughly 4/3, so this raw-byte cap leaves
real headroom rather than cutting it close to a limit this tool doesn't
independently re-derive.

Not gated behind approval by default — a local file read, same posture
as `read_file`, no network or write access involved. Registered by
`register_default_tools`, same as every other default tool; not into
`compy scan`'s own read-only registry (see above) — a deliberate scope
boundary matching `web_fetch`'s and MCP's own, not a technical
limitation (nothing about `read_image` is unsafe there too).

## Git tools

Registered only when `project_root` is actually inside a git working tree
(`git rev-parse --is-inside-work-tree`, checked once at registration
time) — for any other project, none of these are registered at all, and
`register_default_tools`'s `git` return value is `None`. This
auto-detection *is* the awareness mechanism: unlike MCP's explicit
`--mcp-config` opt-in, there is no flag to turn git tools on or off —
either the project is a git repo and the model can see that, or it
isn't and the tools simply don't exist for that run.

Wired into `compy do`, `compy fix`, and `compy chat` (registered by
`register_default_tools`, same as every other default tool). Not
`compy scan` — its nodes are deliberately read-only *by construction*
(see above), and `git_add`/`git_commit`/`git_push` are exactly the kind
of mutation that invariant exists to rule out.

- **`git_status()`** — current branch, staged/unstaged/untracked paths,
  and a `clean` flag. Parses `git status --porcelain=v1 --branch`,
  handling a fresh repository with no commits yet
  (`"## No commits yet on main"`) and a detached `HEAD` (`"## HEAD (no
  branch)"`) as well as the ordinary tracking-branch case.
- **`git_diff(staged=False, path=None)`** — unstaged or staged diff,
  optionally restricted to one path. Output is truncated past
  `max_output_chars` (default 20,000) the same way `run_command`'s is,
  with a `truncated` flag.
- **`git_log(max_count=10)`** — the most recent commits (hash, author,
  date, message), newest first. An empty list on a repository with no
  commits yet is a normal result, not an error.
- **`git_add(paths)`** — stages exactly the given paths. Requires at
  least one non-empty path (`ValueError`) — there is no "stage
  everything" call, matching the Git Safety Protocol's own "prefer
  adding specific files by name" default.
- **`git_commit(message)`** — commits whatever is currently staged.
  Requires a non-empty message (`ValueError`) and refuses
  (`{"success": False, ...}`) if nothing is staged — it never stages
  anything on your behalf; `git_add` the files you want committed first.
- **`git_branch(name, create=True)`** — creates and switches to a new
  branch, or (`create=False`) switches to an existing one.
- **`git_push(remote="origin", branch=None, set_upstream=True)`** —
  pushes the current branch (or an explicit one) to `remote`. There is
  no `--force` option anywhere in this tool's signature — structurally,
  not just by default, matching the Git Safety Protocol's "never
  force-push" unless explicitly asked.
- **`open_pull_request(title, body="", base=None)`** — shells out to the
  `gh` CLI. Only registered when `gh` is actually installed *and* the
  repository has a GitHub-style remote (`git remote get-url origin`
  containing `github.com`), checked once at construction time and
  exposed as `GitTools.pr_tool_available` — a project without both
  simply never sees this tool offered, rather than offering one that
  would immediately fail.

`git_push` and `open_pull_request` (when available) are gated behind
approval by default in every mode that wires them in — visible to
others and hard to reverse, the same reasoning `apply_patch` and an
untrusted MCP tool are gated for — independent of each mode's own
file-edit autonomy flag (`--auto-approve` in chat, `--yes` in fix and
task mode); see `GitTools.gated_tool_names` and
[`mcp.md`](mcp.md#trust-and-the-approval-gate)'s identical pattern for
MCP tools. `git_status`/`git_diff`/`git_log`/`git_add`/`git_commit`/
`git_branch` are not gated — read-only or locally-reversible (an
uncommitted stage or a local branch checkout costs nothing to undo).

`register_default_tools`/`register_git_tools` also take a
`git_mutating`/`mutating` flag (default `True`); `False` registers only
`git_status`/`git_diff`/`git_log` and leaves `git_add`/`git_commit`/
`git_branch`/`git_push`/`open_pull_request` out entirely — not merely
gated, genuinely absent from the tool list a model sees. This is how
[`compy fix --open-pr`](fix-mode.md#-open-pr) makes committing/pushing
mid-finding structurally impossible rather than merely discouraged: the
commit/push/PR for the whole run happens once, deterministically, in
`run_fix` itself, after every finding is done.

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
- **`glob_files`/`search_text` use `fnmatch`, not a real shell glob.**
  `fnmatch`'s `*` matches across directory separators, so there is no
  behavioral difference between `"*.py"` and `"**/*.py"` here — a
  simplification worth knowing if you're used to a shell or `pathlib.glob`
  treating those differently. `search_text`'s `pattern` is also a Python
  regular expression, not a `grep`-flavor one — mostly the same, but not
  identical (e.g. `grep -P`'s Perl extensions have no equivalent here).
  Also, `glob_files`/`search_text`'s result cap and `search_text`'s
  file-size cap are checked independently of `run_command`'s and
  `read_file`'s own caps — the three tools don't share one central limit.
- **`web_fetch`'s SSRF guard is a TOCTOU-prone hostname check, not a
  pinned-address one.** It resolves and classifies a host's addresses
  before connecting (and again on every redirect hop), but the actual
  connection re-resolves independently — a host whose DNS answer
  changes between the check and the connection is not caught. It also
  only decides http(s)-reachable-or-not; it does not rate-limit, cache,
  or dedupe repeated fetches of the same URL the way `ToolCache` caches
  other tool calls (fetches aren't exempted from that cache, but nothing
  here invalidates it if the page's content changes server-side).
- **`read_image` doesn't check pixel dimensions, only file size.** The
  Messages API's hard ceiling is 8000x8000px per image regardless of
  file size, downscaling everything smaller than that automatically —
  checking dimensions ahead of time would need an image-parsing
  dependency this tool deliberately doesn't add (see its own docstring).
  In practice this is a negligible gap: an ordinary screenshot or
  diagram is nowhere near that resolution, and the file-size cap alone
  already rules out most oversized images.
- **No `--force` push, and no merge/rebase/stash tools at all.** The git
  tools cover the everyday stage/commit/branch/push/PR loop, not
  conflict resolution or history rewriting — a structural choice (see
  above), not an oversight, but it means a merge conflict or a needed
  `git stash` still has to go through `run_command`.
- **`open_pull_request` doesn't review, merge, or watch the PR it
  opens.** It only shells out to `gh pr create` and returns the URL —
  there is no equivalent here of this repository's own PR-babysitting
  workflow (autofixing CI, responding to review comments) for a PR the
  agent itself opened.
