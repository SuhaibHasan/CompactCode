# Fix mode — `agentmeshai.fix_mode`

`compy fix <finding-id>` / `compy fix --all --file <path>` — applies a
scan finding's fix, but only after a human approves the exact diff. This
is [`agent.md`](agent.md)'s single-agent loop again, the same engine
[`task-mode.md`](task-mode.md) uses, one finding at a time, with
`apply_patch` marked in `AgentConfig.requires_approval_for`. Fix mode
builds no confirmation mechanism of its own — it pauses and resumes
through the framework's existing approval gate ([`guardrails.md`](guardrails.md)),
exactly as designed.

## The flow, per finding

1. Read the finding from `findings.json` ([`scan-mode.md`](scan-mode.md)'s
   output).
2. Run an `Agent` with `read_file`/`write_file`/`apply_patch`/`glob_files`/`search_text`/`run_command`/`web_fetch`/`read_image`,
   `apply_patch` gated behind approval, goal built from the finding's own
   description and suggested fix.
3. The run pauses the moment the model proposes a patch
   (`RunStatus.WAITING_APPROVAL`) — before it is ever applied.
4. `fix_finding` reads the pending call's tool name, arguments, and the
   model's own co-occurring reasoning text straight off the paused run's
   event log, and calls `approve_fn(finding, PendingPatch)`. Almost
   always `apply_patch` — `PendingPatch.path`/`.diff` are convenience
   properties for that case — but can be an MCP tool's call instead if
   one is configured (see [`mcp.md`](mcp.md)); `approve_fn` can check
   `pending.tool_name` to tell the two apart.
5. `Agent.resume(state, approved=...)` — on approval, the call runs for
   real (an `apply_patch` applies, and the model can continue, typically
   running tests with `run_command`); on rejection, the framework feeds
   back a denial and nothing runs. Exactly one approval decision per
   finding, whatever it turns out to gate — if the model proposes a
   *second* gated call after the first decision (a second patch, or an
   MCP tool call after an already-resolved one), that's reported as
   `failed`, not another prompt.

## Usage

```bash
compy scan ./myproject                    # produces findings.json
compy fix F3 --project-root ./myproject   # or: compy fix --all --file auth.py
```

```
--- Proposed patch for finding F3 (critical) ---
Finding: Hardcoded API key.
File: auth.py
Reasoning: The key should come from the environment, not source.
Diff:
--- auth.py
+++ auth.py
@@ -1,2 +1,2 @@
-API_KEY = "sk-hardcoded-123"
+API_KEY = os.environ["API_KEY"]
Approve this patch? [y/N]: y

Fixed: 1, Skipped: 0, Failed: 0

[FIXED] F3: Applied the fix and confirmed tests still pass.
```

`--yes` auto-approves every `apply_patch` call without prompting — an
escape hatch for scripting, off by default since it defeats the point of
the approval gate; use it deliberately, not as a habit. It does not also
approve an untrusted MCP server's tools (see [MCP tools](#mcp-tools)) or
`git_push`/`open_pull_request` (see [Git tools](#git-tools)) — those
still prompt through the ordinary `approve_fn` path, subject to the same
one-approval-per-finding limit as `apply_patch` itself.

`--open-pr` changes what happens to a fix once it's approved — instead
of leaving it in the working tree, `compy fix` commits it onto a new
branch and opens a pull request. See [`--open-pr`](#-open-pr) below.

## Outcomes

Each finding ends in exactly one of three states, computed from the
run's own events — never just the model's self-report:

- **`fixed`** — approved, the patch applied cleanly (no error from
  `apply_patch`), and no `run_command` issued afterward returned a
  nonzero exit code. Only ever reached when the gated call fix mode
  resolved actually was `apply_patch`.
- **`skipped`** — rejected. Nothing was modified; the framework's
  approval gate guarantees this (a denied call is never executed).
- **`failed`** — covers every other case: a patch conflict (`apply_patch`
  itself erred — stale hash, bad hunk), a test that failed after the fix
  was applied, the model never proposing a patch at all, an approved
  non-`apply_patch` call (an MCP tool, say) after which the model never
  actually proposed a patch, or the run ending some other way (a second
  gated call, a budget ceiling, an ordinary failure).

## Flags

| Flag | Default | What it does |
|---|---|---|
| `finding_id` | — | Fix this one finding by id. |
| `--all` | off | Fix every matching finding instead of just one. |
| `--file PATH` | — | With `--all`, restrict to one file's findings. |
| `--findings-json PATH` | `findings.json` | Where to read findings from. |
| `--project-root` | `.` | Sandbox root for the file-editing/shell tools. If this is a git repository, the [git tools](tools.md#git-tools) are also registered automatically — no flag needed. If it has a `COMPY.md`, its content is prepended to the system prompt — see [`memory.md`](memory.md). |
| `--yes` | off | Auto-approve every `apply_patch` call — see above. |
| `--open-pr` | off | Commit every fix from this run onto one new branch and open one pull request for all of them, instead of leaving them in the working tree. See [`--open-pr`](#-open-pr) below. |
| `--max-cost`, `--max-steps`, `--max-wall-clock` | `1.0` / `10` / `180` | Per-finding budget ceilings (not a total across all findings). |
| `--mcp-config PATH` | off | Connects one or more MCP servers' tools in, shared across every finding. See [MCP tools](#mcp-tools) below and [`mcp.md`](mcp.md). |
| `--confine-command-paths` | off | Refuse a `run_command` call whose arguments (including the command name) resolve outside `--project-root`. See [`task-mode.md`](task-mode.md#flags). |
| `--model`, `--router-settings`, `--optimize`/`--no-optimize`, `--event-log`, `--metrics` | same as `compy do` | See [`task-mode.md`](task-mode.md) — identical semantics, shared flag-building code. |

## MCP tools

`--mcp-config` connects external MCP servers' tools in, registered
alongside `apply_patch` on every finding's own registry — one connected
toolset shared across every finding `--all`/multiple ids process, rather
than reconnecting a server per finding. Every tool from a server not
marked `trusted` is gated, same as `apply_patch`, and subject to the same
one-approval-per-finding limit (see [The flow, per finding](#the-flow-per-finding)
above). See [`mcp.md`](mcp.md) for the full picture.

## Git tools

If `--project-root` is a git repository, the [git tools](tools.md#git-tools)
are registered on every finding's own registry too. Fix mode's system
prompt is deliberately less prescriptive about them than task mode's:
committing a fix is optional here, not expected of every finding — fix
mode's scope is one finding at a time, and the one-approval-per-finding
limit means a model that both calls `git_push` *and* proposes a patch in
the same finding only gets the first one resolved (see
[Outcomes](#outcomes) above). `git_push`/`open_pull_request` are gated
exactly like an untrusted MCP tool call; `--yes` does not auto-approve
them (see [above](#usage)).

## `--open-pr`

Without `--open-pr`, an approved fix stays exactly where `apply_patch`
left it — an uncommitted change in the working tree, same as always.
With it, `run_fix` orchestrates one branch, one commit, and one pull
request for the *whole run* — never one per finding, whether you're
fixing one finding or running `--all` across a dozen:

1. **Preflight**, before any finding is even processed (so no model cost
   is spent on a run that could never become a PR): `project_root` must
   be a git repository with a usable `gh` CLI and a GitHub-style
   `origin` remote (the same `pr_tool_available` check
   [`tools.md`](tools.md#git-tools) describes), and the working tree
   must be clean — no staged or unstaged changes. `run_fix` only ever
   stages the exact files it fixes, so it refuses to guess what a
   pre-existing dirty tree should do; commit or stash first. Any of
   these failing raises `ValueError` (`compy fix` reports it to stderr
   and exits `2`).
2. A new branch (`compy-fix-<timestamp>-<random>`) is created and
   checked out immediately — before the first finding runs — off
   whatever branch you started on. Every finding's own `apply_patch`
   approval works exactly as without `--open-pr`; the fixes land on this
   new branch instead of your original one.
3. **`git_add`/`git_commit`/`git_branch`/`git_push` aren't registered
   for any finding in this run at all** — not merely gated, genuinely
   absent from the tool list a model sees — since committing and
   pushing happens once, deterministically, after every finding is
   done, not per finding. (`git_status`/`git_diff`/`git_log` stay
   available.) This sidesteps [the one-approval-per-finding
   limit](#the-flow-per-finding) entirely: there is nothing left for a
   model to call that could trigger a second gated call mid-finding.
4. Once every finding is done, the ones actually fixed (as always,
   computed from the run's own events, not the model's self-report) are
   shown to you — branch, files, proposed commit message and PR
   title/body — as **one more, separate approval**, on top of each
   finding's own patch approval: that one only ever confirmed a local
   file edit, this one confirms pushing to a remote and opening a pull
   request, the same distinction `git_push`/`open_pull_request` are
   already gated for as tools, just asked once for the whole run instead
   of per call.
5. On approval: the fixed files are staged, committed, pushed, and a
   pull request opened; `compy fix` then switches back to the branch you
   started on, so your checkout ends up exactly where it began plus the
   fix living on a remote branch and a PR, not in your working tree. On
   denial: nothing is discarded — you're left checked out on the new
   branch with the fixes present but uncommitted, free to commit/push it
   yourself or throw it away. If nothing was fixed in the run at all,
   the branch is simply abandoned (never pushed) and you're switched
   back automatically, without ever being asked.

```bash
compy fix --all --open-pr --project-root ./myproject
```

```
--- Proposed patch for finding F3 (critical) ---
...
Approve this patch? [y/N]: y

--- About to open a pull request (2 fix(es)) ---
Branch: compy-fix-20260907-153012-a91f3c (from main)
Files: auth.py, config.py
Title: Fix 2 issues found by compy scan
Body:
Fixes the following issue(s) found by `compy scan`, each reviewed and approved by a human before being committed:

- F3 (auth.py): Hardcoded API key.
- F7 (config.py): Missing input validation.

Opened automatically by `compy fix --open-pr`.
Commit, push, and open this pull request? [y/N]: y

Fixed: 2, Skipped: 0, Failed: 0

[FIXED] F3: Applied the fix and confirmed tests still pass.
[FIXED] F7: Applied the fix and confirmed tests still pass.

Pull request: https://github.com/example/repo/pull/42
```

A precondition failing, a denied PR-level approval, or `git_add`/
`git_commit`/`git_push`/`open_pull_request` itself failing are all
reported the same way — plainly, in `FixSummary.pull_request` (rendered
as the "Pull request: ..." line above) — never silently, and never
mistaken for a successful PR.

## Project memory

If `--project-root` has a `COMPY.md`, its content is prepended to every
finding's system prompt (both variants of it — with or without
`--open-pr`). See [`memory.md`](memory.md).

## The `/scan-fix` chat command

`fix_finding` is also what `compy chat`'s `/scan-fix <report-path>
<finding-id>` command calls, one finding at a time from inside an
existing session rather than a separate CLI invocation — reusing that
session's own interactive approval prompt. Unlike this page's `compy
fix` CLI (which never writes back to `findings.json`), `/scan-fix`
updates that finding's `status` to `"fixed"` in the report on a `"fixed"`
outcome, so a later `/scan` (or `compy scan`) rerun keeps it fixed rather
than reporting it as still open — see [`scan-mode.md`](scan-mode.md#re-scanning-the-same-report-merge_findings)
and [`chat-mode.md`](chat-mode.md#slash-commands).

## Known limitations

- **Exactly one approval per finding.** If the model proposes a second
  patch after the first decision (approved or rejected), fix mode does
  not prompt again — that finding is reported `failed` rather than
  opening a second round. Keeps the interactive flow bounded and
  predictable; a finding that genuinely needs iteration isn't handled in
  one `compy fix` invocation.
- **`--yes` is a real escape hatch, not a safe default.** It exists for
  scripting/CI, and bypasses the entire point of this build step (human
  review of the exact diff before it applies). Nothing in fix mode stops
  you from using it on every finding; that's a deliberate choice you
  make, not one this tool nudges you toward. It only ever concerns
  `apply_patch`, though — it does not also open the gate for an
  untrusted MCP server's tools, a separate trust decision controlled by
  that server's own `trusted` setting.
- **Findings are processed sequentially, one independent `Agent` run at
  a time** — no task graph here (unlike scan mode), since applying
  patches to possibly-overlapping files concurrently would be its own
  hazard, not a performance win worth the risk.
- **The reasoning shown alongside a diff depends on the model actually
  including text in the same turn as its `apply_patch` call.** The
  system prompt asks for this explicitly, but a model that calls
  `apply_patch` with no accompanying text will show an empty reasoning
  line — not a bug, just nothing to show.
- **`--open-pr` is `compy fix` only — `/scan-fix` (inside `compy chat`)
  doesn't have an equivalent.** `/scan-fix` fixes one finding at a time
  inside an already-open, possibly long-running session; "one branch
  and one PR for the whole run" doesn't map cleanly onto that the way it
  does onto a single `compy fix`/`compy fix --all` invocation. Use
  `compy fix --open-pr` (as its own CLI invocation) if you want a PR out
  of findings you found via `/scan` in a chat session.
- **`--open-pr` requires a clean working tree up front, and doesn't
  clean up an abandoned branch.** A dirty tree is refused outright
  rather than guessed about (see [above](#-open-pr)); if a run fixes
  nothing, the empty branch it created is left behind locally (never
  pushed, harmless, but not deleted either) rather than removed
  automatically.
