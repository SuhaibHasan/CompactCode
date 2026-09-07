# MCP integration — `agentmeshai.mcp_integration`

Connects to external [MCP](https://modelcontextprotocol.io) servers and
registers their tools onto an ordinary
[`ToolRegistry`](registry.md) — exactly like
[`register_default_tools`](tools.md) registers this repository's own
tools. Nothing about the [agent loop](agent.md), executor, cache,
[approval gate](guardrails.md), or [replay](event-log.md#replay) needed
to change to add them; an MCP tool's result is logged, cached, gated, and
replayed exactly like `read_file`'s or `run_command`'s.

**Wired into `compy chat` only, for now.** Task mode has no
approval-resolution loop at all (it would simply hang forever on a gated
MCP call), and fix mode's approval display is hard-wired around an
`apply_patch` diff specifically. Chat mode already has a human watching
in real time and a working resolution loop, so it's the first — and so
far only — home for this. Extending to `compy do`/`compy fix` is real,
undone follow-up work, not a design limitation of the client itself.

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
compy chat --project-root ./myproject --mcp-config mcp_settings.example.json
```

At the library level:

```python
from agentmeshai.chat_mode import ChatSession
from agentmeshai.mcp_integration import MCPSettings, MCPToolset

settings = MCPSettings.from_file("mcp_settings.example.json")
toolset = MCPToolset(settings)
toolset.connect()  # spawns every configured server now, fails loud if one can't start

session = ChatSession("./myproject", mcp_toolset=toolset)
...
toolset.close()  # the caller owns this -- ChatSession does not close it
```

`ChatSession` (and the CLI) do not own a toolset's lifecycle: the caller
builds and `connect()`s it, passes it in, and is responsible for
`close()`-ing it once done — the same shape `router=`/`context_optimizer=`
already have, except those hold no live resources and an `MCPToolset`
does (one subprocess per server). `compy chat --mcp-config ...` handles
this for you, closing it in a `finally` regardless of how the session
ends.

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
of `--auto-approve`, which only ever concerns `apply_patch`. An external
server neither this framework nor its author vetted is a different trust
decision than "auto-approve my own file edits," and the two are kept
separate on purpose: `--auto-approve --mcp-config ...` still prompts for
every untrusted MCP tool call. Mark a server `"trusted": true` only once
you've actually reviewed what it does — then its tools run without a
prompt, same as any other autonomous tool call.

A paused MCP tool call goes through the same
`PendingChatApproval`/`approve_fn` mechanism `apply_patch` pauses already
use ([`chat-mode.md`](chat-mode.md)) — generalized for this: `tool_name`
and `params` are always populated (for any gated tool), while `path`/
`diff` are convenience properties over `params` that only make sense for
`apply_patch` specifically. The CLI's interactive prompt shows the real
diff for `apply_patch` and a generic tool name + JSON arguments dump for
anything else.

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
- **Task mode and fix mode don't wire this in at all** — see the note at
  the top. Scan mode won't either: its nodes are deliberately read-only
  *by construction* (only `read_file`/`glob_files`/`search_text` are ever
  registered), and an arbitrary MCP tool would break that invariant
  outright.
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
