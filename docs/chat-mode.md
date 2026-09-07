# Chat mode — `agentmeshai.chat_mode`

`compy chat` — an interactive, persistent REPL, and the default surface:
running `compy` with no subcommand at all is exactly `compy chat` (see
`agentmeshai.cli.main`'s own docstring) — `do`/`scan`/`fix` remain their
own subcommands for scripting, and are also reachable from inside a chat
session as `/scan`, `/scan-fix`, `/scan-verify` (see
[Slash commands](#slash-commands) below). Unlike every other mode in this
repository, this is not one run to completion: it is [`agent.md`](agent.md)'s
single-agent loop wrapped in a session that keeps the conversation going
across turns, so a later turn can refer back to an earlier one ("what did I
just ask you to do?") the same way a real chat does. File edits still go
through the framework's own approval gate ([`guardrails.md`](guardrails.md))
— a real prompt before every `apply_patch`, by default.

## Why this needed new `Agent` methods

`run()`/`resume()` ([`agent.md`](agent.md#pausing-and-resuming)) are built
around exactly one run at a time, reconstructed from that run's own
recorded events. That is deliberately how a paused run survives a process
restart — but it also means each call only ever knows about one run's own
goal, not an ongoing multi-turn conversation. Re-summarizing history into a
fresh goal every turn would be lossy; reusing one `run_id` across turns
runs straight into `resume()`'s single-turn reconstruction.

So `Agent` gained two methods built for this trade instead:
[`run_turn` and `resume_turn`](agent.md#persistent-sessions-run_turn--resume_turn) —
they operate on a live, in-memory `messages` list that persists across
calls, reusing every bit of `run()`/`resume()`'s own machinery (budget
checks, compression, routing, tool execution) underneath. `ChatSession` is
the thin wrapper built on top of the two.

## Usage

```bash
compy chat --project-root ./myproject
```

```
Chat session started. Type /exit to quit, /cost for running totals,
/scan [path] to scan for issues, /scan-fix <report> <id> to fix one,
/scan-verify <report> <id> to record a manual fix, /help to list these
again. While a turn is running, type a new message and press Enter to
interrupt it and redirect — it stops at the next safe point, not
mid-tool-call.

you> What's in config.py?
assistant> It contains a single load() function that reads settings from a JSON file.
[tokens: 812 total (760 in / 52 out) | cost: $0.0031]

you> Add a docstring to load()
--- Proposed patch ---
File: config.py
Reasoning: Adding a short docstring describing load()'s behavior.
Diff:
--- config.py
+++ config.py
@@ -1,2 +1,3 @@
 def load(path):
+    """Read settings from the JSON file at `path`."""
     return json.load(open(path))
Approve this patch? [y/N]: y

assistant> Added a docstring to load().
[tokens: 1904 total (1780 in / 124 out) | cost: $0.0074]

you> /cost
[tokens: 1904 total (1780 in / 124 out) | cost: $0.0074]

you> /exit

Session summary:
  Turns: 2
  Files touched: 1
    - config.py
  Tokens used: 1780 in / 124 out / 1904 total
  Estimated cost: $0.0074
  Duration: 47.2s
```

`--auto-approve` skips the prompt for the whole session (task-mode-style
autonomy) — same escape-hatch trade-off as fix mode's `--yes`: convenient
for scripting or a trusted session, but it bypasses the human sign-off this
build step exists to provide.

## `ChatSession`

```python
from agentmeshai.chat_mode import ChatSession

session = ChatSession(
    "./myproject",
    auto_approve=False,          # a real prompt before every apply_patch
    max_cost_usd=2.0,            # per-turn ceiling
    max_steps=30,                # per-turn
    max_wall_clock_seconds=600.0,  # per-turn
    session_max_cost_usd=20.0,   # whole-session ceiling, on top of the per-turn one
    session_max_turns=200,       # whole-session ceiling
    session_max_wall_clock_seconds=4 * 3600.0,  # whole-session ceiling
    event_log_path=None,         # None = in-memory only, opt-in to record
)

state = session.send(
    "add a docstring to load()",
    approve_fn=lambda pending: True,  # called once per gated-tool pause
)
print(session.summary())
```

`send()` calls `Agent.run_turn(self.messages, user_message, ...)`, then, for
as long as the turn comes back `WAITING_APPROVAL`, extracts the pending
call's tool name, params, and reasoning off the paused state (`pending.path`/
`pending.diff` are convenience properties over `params` for the
`apply_patch` case specifically — see [`mcp.md`](mcp.md) for the other
tool this generalizes to) and calls
`agent.resume_turn(self.messages, state, approved=approve_fn(pending), ...)`.
Unlike fix mode's one-approval-per-finding limit, a single chat turn can
pause more than once (`read_file` then `apply_patch` on one file, then the
same on a second file, say) — a human is actively present in a chat session
to keep answering, so there is no reason to cut it off after one prompt.
An `approve_fn` that returns nothing usable, or is omitted entirely on a
session not built with `auto_approve=True`, is treated as a rejection
rather than left hanging — nothing executes without an explicit yes.

Conversation history (`session.messages`) is kept in memory only unless
`event_log_path` is given — recording is opt-in here exactly like every
other mode in this repository, not automatic just because a chat session
happens to run many turns.

## `/cost` and the session summary

`session.summary()` returns a `ChatSessionSummary`:

| Field | What it counts |
|---|---|
| `turns` | User messages sent so far. |
| `files_touched` | Distinct paths successfully modified via `write_file`/`apply_patch`, in first-touched order — a rejected or failed call is never counted. |
| `total_input_tokens`, `total_output_tokens` | Summed across every model call the session has made, across every turn. |
| `total_cost_usd` | This session's running total (an estimate, not a billed amount). |
| `duration_seconds` | Wall-clock time since the session started. |

The CLI prints a compact one-line version of tokens/cost after every turn
and on `/cost`, and the full multi-line `format_chat_summary()` rendering
once, on exit (`/exit`, `/quit`, Ctrl-D, or Ctrl-C) — the same summary
whether the session ran zero turns or many. When a session-wide ceiling
was hit, the summary also carries a `Budget: EXCEEDED — ...` line naming
which one and its values at the breach.

## Slash commands

Anything typed starting with `/` is a command, resolved entirely by the
CLI layer (`agentmeshai.cli._run_chat`) — never sent to the model as a
chat message, including one it doesn't recognize (reported as `Unknown
command`, not silently forwarded). `/exit`/`/quit`/`/cost` are the
original three; these three wrap `scan_mode`/`fix_mode` the same way the
`compy scan`/`compy fix` subcommands do, just from inside an existing
session instead of a separate invocation:

- **`/scan [path]`** — runs `run_scan` (default: this session's own
  `--project-root`), then merges the result into
  `<project-root>/findings.json` rather than overwriting it —
  `merge_findings` ([`scan-mode.md`](scan-mode.md#merge_findings)) keeps
  a finding's id and `"fixed"` status stable across repeated scans,
  additive rather than a blind replace.
- **`/scan-fix <report-path> <finding-id>`** — the same `fix_finding`
  engine `compy fix` uses for one finding, reusing this session's own
  interactive approval prompt (and `--auto-approve`'s same apply_patch-only
  scope) rather than a separate CLI invocation. A `"fixed"` outcome marks
  that finding `"fixed"` in the report, in place; `"skipped"`/`"failed"`
  leave it `"open"`, since nothing actually changed.
- **`/scan-verify <report-path> <finding-id>`** — for a finding fixed by
  hand, outside `/scan-fix`'s own flow: re-checks whether the issue is
  actually gone (`scan_mode.verify_finding`) and marks it `"fixed"` in the
  report if so — left `"open"` if the issue is still there, or the check
  itself was inconclusive (never guessed).
- **`/remember <note>`** — appends `<note>` to this project's `COMPY.md`
  (see [Project memory](#project-memory--remember) below), and updates
  this session's own live system prompt so it's already in effect on the
  very next turn, not just for a future session.

Each of the first three prints its own result directly to the terminal;
none of it becomes part of `session.messages`, so a later ordinary chat
turn doesn't automatically "know" a scan ran or a finding was fixed unless
you mention it yourself — a real (documented, not yet closed) gap, not an
oversight, in the same spirit as [Known limitations](#known-limitations)
below.

## Project memory (`/remember`)

If `--project-root` has a `COMPY.md`, its content is prepended to the
system prompt at session start — conventions, gotchas, or context
recorded by a person, never by the model itself. See
[`memory.md`](memory.md) for the full picture (why it's manual-only, the
truncation cap, and why `compy scan` doesn't get it).

`/remember <note>` is this session's way of adding to it without leaving
the terminal:

```
you> /remember Never touch legacy/ -- it's frozen and unmaintained.
Remembered in ./COMPY.md.
```

Unlike `compy do`/`compy fix` (each a fresh, one-shot run), `compy chat`
is long-lived, so `ChatSession.remember()` doesn't just write the file —
it rebuilds `self.config.system_prompt` from `COMPY.md`'s new content, in
place, on the exact `AgentConfig` the session's `Agent` already holds.
`Agent` reads `config.system_prompt` fresh on every model call, so a note
you `/remember` mid-session is already in effect on that same session's
very next turn — no restart needed.

## Mid-run interruption

`compy do`/`compy scan`/`compy fix` are fire-and-forget — once started,
there's no way to redirect or stop one short of killing the process.
`compy chat` is the one mode that can be interrupted mid-turn: type a
new message and press Enter while a turn is actively running (a
tool-call loop, a long model response), and it takes effect the moment
the turn reaches its next safe point — after whichever tool call is
currently in flight finishes, before the next model call starts. Never
mid-tool-call: an `apply_patch`/`run_command` already underway always
completes, so nothing is left half-applied.

```
you> refactor the auth module to use the new session class
[reads auth.py, proposes a patch...]
never mind, just add a docstring to the login function instead

[Interrupted — continuing with your new message]
[tokens: 2104 total (1920 in / 184 out) | cost: $0.0098]

assistant> Added a docstring to login().
```

This is `Agent.run_turn`/`resume_turn`'s `cancel_check` parameter (see
[`agent.md`](agent.md#mid-turn-interruption-cancel_check)), wired up by
`compy chat`'s own REPL: one background thread owns stdin for the whole
session (a persistent-session's own turn loop and the REPL's next
prompt both need "the next line," and only one thing may ever call the
real `input()` at a time, or two readers would race for the same
line), feeding a queue that `session.send`'s `cancel_check` polls once
per step. A line already waiting when a turn *starts* is never treated
as an interrupt of it — only one that arrives while the turn is
actually running — so a message typed just before the turn began
becomes that turn's own input, not an immediate redirect of it; only
what's typed *after* the turn is under way can interrupt it.

Ctrl-C (`KeyboardInterrupt`) is a different, harder stop, unrelated to
this mechanism — it ends the session outright rather than redirecting
a turn.

## Streaming

`compy chat` prints each turn's answer as it arrives by default, rather
than waiting for the whole response — the "assistant> " prefix appears
on the first chunk of actual text, so a turn that streams nothing (a
tool-only turn, a refusal, a session-budget refusal that never attempts a
turn at all) never leaves a bare, unfinished prefix behind. `--no-stream`
prints the full answer at once instead, exactly like every earlier
version of chat mode did.

At the library level, pass `stream_callback` to `ChatSession` — called
with each text delta as it arrives:

```python
session = ChatSession("./myproject", client=client, stream_callback=lambda text: print(text, end=""))
```

This is `Agent`'s own `stream_callback` ([`agent.md`](agent.md#streaming-a-calls-text-as-it-arrives))
passed straight through — omit it (the default at the library level,
unlike the CLI) and a turn's answer arrives all at once when `send()`
returns, exactly as before streaming existed. Either way `send()`'s
returned `RunState` and `session.summary()`'s totals are identical —
streaming only adds a side channel for a live UI, never changes what a
turn actually did or what gets recorded.

**Streaming only applies without `--router-settings`/`router=`.** No
`ProviderAdapter` has a streaming counterpart to `.call()`, so a routed
session always prints (or hands `stream_callback`) the full answer at
once regardless of `--stream`/`--no-stream` — a silent, honest
degradation rather than an error, since the end result (the same
complete answer) is unaffected either way.

## Session-wide budget ceilings

Each turn's own `max_cost_usd`/`max_steps`/`max_wall_clock_seconds` bound
that one turn — a framework `AgentConfig` ceiling is inherently per-run,
and a chat turn is one run. On top of those, `session_max_cost_usd`,
`session_max_turns`, and `session_max_wall_clock_seconds` bound the whole
session, checked against its cumulative totals (the same numbers
`summary()` reports) before every new turn starts — reusing the exact
`BudgetGuard` a single run's own ceilings go through, just at session
granularity instead of per-run. Any of the three can be set to `None` (or
passed as `0`/negative via the CLI flags) to disable it.

Once any one is reached, `send()` refuses immediately — no further model
call is made, not even a cheap one — and keeps refusing for the rest of
the session's life, even if a later check would technically no longer
trip (a session that hit its turn ceiling doesn't un-trip just because no
more turns are being counted against it). The refused turn comes back
with `status=RunStatus.BUDGET_EXCEEDED` and `final_answer=None`, exactly
like a per-turn budget breach reads, and `session.session_budget_exceeded`
holds the reason for the rest of the session's life. `compy chat`'s REPL
prints that reason and stops prompting rather than bounce every further
message off the same refusal.

The breach message names the limit using `BudgetGuard`'s own vocabulary
(`"steps"` for the turn ceiling, `"cost_usd"`, `"wall_clock_seconds"`) —
the same terminology a per-run budget breach uses, since this reuses that
exact guard rather than inventing session-specific wording.

## Flags

| Flag | Default | What it does |
|---|---|---|
| `--project-root` | `.` | Sandbox root for the file-editing/shell tools. If this is a git repository, the [git tools](tools.md#git-tools) are also registered automatically — no flag needed. If it has a `COMPY.md`, its content is prepended to the system prompt — see [Project memory](#project-memory--remember) below. |
| `--auto-approve` | off | Skip the `apply_patch` prompt for the whole session. |
| `--stream`/`--no-stream` | on | Print each turn's answer as it arrives instead of all at once. No effect with `--router-settings` — see [Streaming](#streaming). |
| `--max-cost` | `2.0` | USD budget ceiling per turn. |
| `--max-steps` | `30` | Reasoning/tool-call step ceiling per turn. |
| `--max-wall-clock` | `600.0` | Wall-clock ceiling per turn, in seconds. |
| `--session-max-cost` | `20.0` | USD budget ceiling for the whole session, on top of the per-turn one. `0` or negative disables it. |
| `--session-max-turns` | `200` | Turn ceiling for the whole session. `0` or negative disables it. |
| `--session-max-wall-clock` | `14400.0` (4h) | Wall-clock ceiling for the whole session, in seconds. `0` or negative disables it. |
| `--confine-command-paths` | off | Refuse a `run_command` call whose arguments (including the command name) resolve outside `--project-root`. See [`task-mode.md`](task-mode.md#flags). |
| `--mcp-config` | off | Path to an MCP settings JSON file connecting one or more MCP servers' tools into this session. Every tool from a server not marked `trusted` is gated, independent of `--auto-approve`. See [`mcp.md`](mcp.md). |
| `--model`, `--router-settings`, `--optimize`/`--no-optimize`, `--event-log`, `--metrics` | same as `compy do` | See [`task-mode.md`](task-mode.md) — identical semantics, shared flag-building code. |

## MCP tools

`--mcp-config` connects one or more external [MCP](https://modelcontextprotocol.io)
servers' tools into the session, registered onto the same `ToolRegistry`
as `read_file`/`apply_patch`/etc. — an MCP tool's result is logged,
cached, gated, and replayed exactly like any other tool's. Every tool
from a server not marked `trusted` in the config is approval-gated by
default, through the same `PendingChatApproval`/`approve_fn` mechanism
`apply_patch` already pauses on — generalized here to show a tool name
and its raw arguments for anything that isn't `apply_patch` specifically,
since there's no diff to render. See [`mcp.md`](mcp.md) for the full
picture: settings file shape, the trust model (also wired into `compy do`
and `compy fix` — the `/scan-fix` slash command above reuses `compy
fix`'s own engine, an already-connected toolset included), and the
sync/async bridge that makes it work in a framework that's otherwise
synchronous end to end.

## Git tools

If `--project-root` is a git repository, the [git tools](tools.md#git-tools)
(`git_status`/`git_diff`/`git_log`/`git_add`/`git_commit`/`git_branch`/
`git_push`, and `open_pull_request` if `gh` is installed and the remote
is a GitHub one) are registered onto the same `ToolRegistry` too — no
flag needed, unlike MCP's explicit opt-in. The system prompt tells the
model to check `git_status` if it needs to know the current branch or
whether there are uncommitted changes, and to stage/commit explicitly
(specific files via `git_add`, never everything) rather than assuming
what should be included. `git_push`/`open_pull_request` are gated
through the same `PendingChatApproval`/`approve_fn` mechanism as an
untrusted MCP tool call — independent of `--auto-approve`, which only
ever concerns `apply_patch`.

## Known limitations

- **No replay support.** There is no `replay_from` for `run_turn`/
  `resume_turn` — a chat session's later turns aren't a fixed, reproducible
  script the way a `run()`'s single goal is, so nothing here can be
  deterministically replayed the way [`agent.md`](agent.md#replay)'s
  `run()` can.
- **A pause resumes in-process only.** `resume_turn` continues directly
  from the live `messages` list held in memory, not by reconstructing from
  recorded events the way `resume()` does — correct for a session that
  never leaves the same process, but it means a paused chat turn cannot be
  resumed from a different process the way a paused `run()` can.
- **`--auto-approve` is a real escape hatch, not a safe default** — same
  trade-off as fix mode's `--yes`: it bypasses the human review this build
  step exists to provide, for the whole session, not just one call. It
  only ever concerns `apply_patch`, though — it does not also open the
  gate for an untrusted MCP server's tools, which are a separate trust
  decision controlled by that server's own `trusted` setting.
- **Streaming silently does nothing with a router configured.** No
  `ProviderAdapter` has a streaming counterpart, so `--stream` (on by
  default) has no visible effect once `--router-settings` is also given —
  the full answer still prints correctly, just all at once rather than
  incrementally. Not an error, since nothing about the answer itself
  changes; easy to miss if you expect streaming and routing to compose.
- **History held in memory only, unless `--event-log` is given.** Nothing
  about a chat session is recorded to disk by default; closing the process
  loses the conversation.
- **A slash command's result never joins the ongoing conversation.**
  `/scan`, `/scan-fix`, and `/scan-verify` print directly to the
  terminal and update `findings.json` on disk, but nothing about them is
  added to `session.messages` — a later chat turn has no idea a scan ran
  or a finding got fixed unless you say so yourself. Folding a command's
  result into the session's own history (so a later turn could say "fix
  the critical one from that scan") is real, undone follow-up work, not
  a limitation of the underlying engines.
- **`/scan [path]` always writes its report to
  `<project-root>/findings.json`**, never to wherever `path` itself is —
  scanning a subdirectory doesn't get its own report file. Matches "the
  root of the project" rather than "the root of whatever was scanned."
- **Mid-run interruption is "type + Enter," not an instant keypress.**
  There's no raw-terminal-mode handling here (no ESC-to-interrupt) — you
  have to finish typing your redirect and press Enter before it takes
  effect, the same as any other line this REPL reads. A real terminal
  still echoes what you type as you type it, so you see your own
  keystrokes appear even while the assistant's output is still printing;
  there's just no dedicated "you are now interrupting" indicator until
  Enter lands. Ctrl-C remains a separate, harder stop that ends the
  session outright, not a redirect.
- **An interrupt can only be noticed between steps, never mid-tool-call
  or mid-model-response.** A long-running `run_command` (a slow test
  suite, say) or a single long model response can't be cut short — the
  redirect takes effect right after that step finishes, not sooner. This
  is deliberate: interrupting a tool call already in progress would risk
  a half-applied patch or a killed-mid-write process, not just a
  slower-than-liked wait.
- **`/remember` is one flat, growing file, never parsed or pruned.** See
  [`memory.md`](memory.md#known-limitations) for the rest — no per-note
  editing/removal short of hand-editing `COMPY.md`, and it isn't wired
  into `compy scan` at all.
