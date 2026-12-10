# MCP integration — `agentmeshai.mcp_integration`

Connects to external [MCP](https://modelcontextprotocol.io) servers and
registers their tools onto an ordinary
[`ToolRegistry`](registry.md) — exactly like
[`register_default_tools`](tools.md) registers this repository's own
tools. Nothing about the [agent loop](agent.md), executor, cache,
[approval gate](guardrails.md), or [replay](event-log.md#replay) needed
to change to add them; an MCP tool's result is logged, cached, gated, and
replayed exactly like `read_file`'s or `run_command`'s.

**Wired into `compy do`, `compy fix`, and `compy chat`.** Not `compy
scan`: its nodes are deliberately read-only *by construction* (only
`read_file`/`glob_files`/`search_text` are ever registered), and an
arbitrary MCP tool would break that invariant outright.

## Installing

MCP support is an optional dependency, imported lazily (the same way
`anthropic` is lazily imported in `Agent.client`) — importing
`agentmeshai.mcp_integration` never requires it; only actually connecting
to a server does, with a clear `MCPNotInstalledError` if it isn't
installed.

```bash
pip install "agentmeshai[mcp]"
```

## Settings file

```json
{
  "servers": {
    "filesystem": {
      "command": "npx",
      "args": ["-y", "@modelcontextprotocol/server-filesystem", "/tmp/allowed-dir"],
      "trusted": false
    }
  }
}
```

See [`mcp_settings.example.json`](../mcp_settings.example.json). Each
server entry: `command` (required), `args`, `env`, `cwd`, `trusted`
(default `false` — see below). Only the stdio transport is supported —
the server is a subprocess this client spawns and talks JSON-RPC to over
its stdin/stdout, not a remote HTTP/SSE endpoint.

## Usage

```bash
compy do "check the API docs, then add a client" --mcp-config mcp_settings.example.json --yes
compy fix F3 --mcp-config mcp_settings.example.json
compy chat --project-root ./myproject --mcp-config mcp_settings.example.json
```

At the library level, the same toolset works with any of the three:

```python
from agentmeshai.chat_mode import ChatSession
from agentmeshai.mcp_integration import MCPSettings, MCPToolset

settings = MCPSettings.from_file("mcp_settings.example.json")
toolset = MCPToolset(settings)
toolset.connect()  # spawns every configured server now, fails loud if one can't start

session = ChatSession("./myproject", mcp_toolset=toolset)
# or: run_task(..., mcp_toolset=toolset, auto_approve_gated_calls=...)
# or: run_fix(..., mcp_toolset=toolset, approve_fn=...) / fix_finding(..., mcp_toolset=toolset, ...)
...
toolset.close()  # the caller owns this -- no mode closes it for you at the library level
```

None of `run_task`/`fix_finding`/`run_fix`/`ChatSession` own a toolset's
lifecycle: the caller builds and `connect()`s it, passes it in, and is
responsible for `close()`-ing it once done — the same shape
`router=`/`context_optimizer=` already have, except those hold no live
resources and an `MCPToolset` does (one subprocess per server). Each CLI
subcommand handles this for you, closing it in a `finally` regardless of
how the run ends. `run_fix` reuses one connected toolset across every
finding it processes (each still gets its own fresh `ToolRegistry` —
`MCPToolset.register` is safe to call once per finding this way) rather
than reconnecting a server once per finding.

## Every tool from a server is namespaced

A server's tool named `read_file` is registered as
`mcp__<server_name>__read_file` — namespaced so two different servers can
never collide with each other (`ToolRegistry.register`'s own
`DuplicateToolError` still catches a genuine collision, e.g. against this
framework's own tool names, since `replace=False` by default), and
visibly distinct in logs and in an approval prompt from this framework's
own tools.

## Trust and the approval gate

**Every tool from a server not marked `trusted` is approval-gated by
default**, merged into `AgentConfig.requires_approval_for` — independent
of each mode's own file-edit autonomy flag (chat's `--auto-approve`,
fix's `--yes`), which only ever concerns `apply_patch`. An external
server neither this framework nor its author vetted is a different trust
decision than "auto-approve my own file edits," and the two are kept
separate on purpose: `--auto-approve`/`--yes` together with
`--mcp-config ...` still prompts (or, in task mode, still denies) for
every untrusted MCP tool call. Mark a server `"trusted": true` only once
you've actually reviewed what it does — then its tools run without a
prompt, same as any other autonomous tool call.

How a gated call actually gets resolved differs by mode, since each has a
different answer to "who's watching":

- **`compy chat`** — a human is watching in real time. A paused call goes
  through the same `PendingChatApproval`/`approve_fn` mechanism
  `apply_patch` pauses already use ([`chat-mode.md`](chat-mode.md)) —
  generalized for this: `tool_name` and `params` are always populated
  (for any gated tool), while `path`/`diff` are convenience properties
  over `params` that only make sense for `apply_patch` specifically. The
  CLI's interactive prompt shows the real diff for `apply_patch` and a
  generic tool name + JSON arguments dump for anything else.
- **`compy fix`** — same generalized `PendingPatch`/`approve_fn`
  mechanism ([`fix-mode.md`](fix-mode.md)), with the same one-approval-
  per-finding limit as always: if a model checks an untrusted MCP tool
  *and* proposes a patch in the same finding, only the first pause gets
  resolved via `approve_fn` — the second is reported `failed`, exactly
  as a second `apply_patch` proposal already was before MCP tools
  existed. Reaching `COMPLETE` after approving a non-`apply_patch` call
  is reported `failed` too (`"...never actually proposed a patch..."`),
  never mistaken for a successful fix — `apply_patch` is unconditionally
  gated regardless of what else is, so if it had actually been called,
  it would have paused again instead of completing.
- **`compy do`** — nobody is watching an unattended run. There's no
  `approve_fn` here at all; `run_task` resolves any pause itself using
  `auto_approve_gated_calls` (`--yes`) as a blanket per-run policy —
  approve every gated call, or (the default) deny every one, feeding the
  denial back to the model exactly like a human's "no" would, rather than
  leaving the run stuck at `WAITING_APPROVAL` forever. The same flag also
  resolves `git_push`/`open_pull_request` pauses if this project is a git
  repository — see [`tools.md`](tools.md#git-tools) — since both are just
  gated tool calls from `run_task`'s point of view, MCP or not.

## Replay, unmodified

An MCP tool call is logged as an ordinary `TOOL_RESULT` event exactly
like any other tool's. Replay ([`event-log.md`](event-log.md#replay))
serves that recorded result back without ever calling the registered
function — so a run that called an MCP tool replays correctly even
without that server installed or running anymore. Nothing about MCP
integration required a single change to the replay mechanism; this is a
direct consequence of tools already being replay-safe by construction.

## The sync/async bridge

This framework is synchronous end to end; the `mcp` SDK is asyncio-based,
and a session is meant to be a long-lived connection, not reconnected per
call. `MCPServerConnection` runs one background thread with its own event
loop per server — established once by `connect()`, torn down once by
`close()` — and each tool call schedules a coroutine onto that loop and
blocks for the result. This is what lets a plain synchronous function
(what `SafeToolExecutor` actually calls) be the thing registered, with no
change anywhere else in the agent loop.

## Known limitations

- **stdio only.** No HTTP/SSE/streamable-HTTP transport support yet — a
  remote MCP server isn't reachable through this client.
- **`compy scan` doesn't wire this in at all** — see the note at the top;
  its nodes are deliberately read-only *by construction*, and an
  arbitrary MCP tool would break that invariant outright.
- **Task mode's resolution policy is blanket, not per-tool.**
  `auto_approve_gated_calls`/`--yes` approves (or, off, denies) *every*
  gated call an unattended run makes — MCP or git alike — there's no way
  to trust one server's tools but not another's (or trust `git_push` but
  not an untrusted MCP tool) for a single `agent do` invocation short of
  marking the server itself `trusted` in the config (a standing decision,
  not a per-run one).
- **A non-text, non-structured content block becomes a placeholder
  string**, not real content — `[image content omitted — not rendered as
  text]` and similar. This framework's tool results are text (or
  JSON-serializable data) fed back to the model as a `tool_result` block;
  there's no multimodal tool-result path to hand an image through even if
  one were rendered.
- **One tool call at a time, per connection** — `MCPServerConnection`
  doesn't pipeline concurrent calls to the same server; a second call
  waits for the first to return. Fine for a chat session's turn-by-turn
  nature, a real constraint if a future mode wanted concurrent MCP calls
  the way `Orchestrator`'s nodes run concurrently.
- **A crashed server surfaces as an ordinary tool error, not a
  reconnect.** If a server's subprocess dies mid-session, the next call to
  it fails (propagating whatever the transport raises, becoming a normal
  `ToolResult.error` like any other tool failure) — nothing here
  automatically restarts it.
- **No output size limits of its own.** Unlike `run_command`'s
  `max_output_chars` or `search_text`'s file-size cap, a large MCP tool
  result is fed back to the model exactly as the server returned it.
