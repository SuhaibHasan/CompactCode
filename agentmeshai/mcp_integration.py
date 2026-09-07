"""MCP (Model Context Protocol) client integration.

Connects to external MCP servers over stdio and registers their tools
onto an ordinary :class:`~agentmeshai.registry.ToolRegistry`, exactly like
:func:`~agentmeshai.tools.register_default_tools` registers this
repository's own tools — nothing about the agent loop, executor, cache,
approval gate, or replay needed to change to add them. That last one is
worth dwelling on: replay (:mod:`agentmeshai.event_log`) serves a
recorded ``TOOL_RESULT`` back without ever calling the registered
function at all, so a run that called an MCP tool replays correctly even
without that MCP server installed or running — the same property every
other tool already has, for free.

The official ``mcp`` package is an *optional* dependency, imported lazily
(the same way ``anthropic`` is lazily imported in
:class:`~agentmeshai.agent.Agent`) — importing this module never requires
it; only actually connecting to a server does, with a clear error if it
isn't installed.

Bridging sync and async: this framework is synchronous end to end
(:class:`~agentmeshai.registry.SafeToolExecutor` calls a tool as plain
``func(**params)``), but the ``mcp`` SDK is asyncio-based, and an MCP
session is meant to be a long-lived connection — reconnecting per call
would be slow and wrong. :class:`MCPServerConnection` resolves this by
running one persistent background thread with its own event loop per
server, established once and torn down once; each tool call schedules a
coroutine onto that loop and blocks for the result, which is what lets a
plain synchronous tool function be the thing actually registered.
"""

from __future__ import annotations

import asyncio
import json
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional, Union

from .models import ToolSchema
from .registry import ToolRegistry

if TYPE_CHECKING:
    from mcp import ClientSession
    from mcp.types import Tool

__all__ = [
    "DEFAULT_CALL_TIMEOUT_SECONDS",
    "DEFAULT_STARTUP_TIMEOUT_SECONDS",
    "MCPConnectionError",
    "MCPNotInstalledError",
    "MCPServerConnection",
    "MCPServerSettings",
    "MCPSettings",
    "MCPToolError",
    "MCPToolset",
]

#: How long `connect()` waits for a server to start, initialize, and list
#: its tools before giving up.
DEFAULT_STARTUP_TIMEOUT_SECONDS = 30.0

#: How long one tool call is allowed to run before timing out. `None`
#: means unlimited — some MCP tools (e.g. a long-running build) may
#: legitimately need more than a short default.
DEFAULT_CALL_TIMEOUT_SECONDS: Optional[float] = None

#: How long `close()` waits for the background thread to exit.
_SHUTDOWN_TIMEOUT_SECONDS = 10.0

#: Identifies this client to every MCP server it connects to.
_CLIENT_NAME = "compy"
_CLIENT_VERSION = "0.1.0"


class MCPNotInstalledError(ImportError):
    """Raised when MCP support is used without the ``mcp`` package installed."""


class MCPConnectionError(RuntimeError):
    """Raised when an MCP server fails to start, initialize, or respond."""


class MCPToolError(RuntimeError):
    """Raised when an MCP tool call completes but the server reports failure.

    This is the MCP-level "the tool ran and said it failed" outcome
    (`CallToolResult.isError`), distinct from a transport/connection
    failure (which raises whatever exception the underlying transport
    raises) — both end up as an ordinary `ToolResult.error` either way,
    via `SafeToolExecutor`'s existing catch-all, exactly like any other
    tool's failure.
    """


def _import_mcp() -> Any:
    """Import the ``mcp`` package, or raise a clear, actionable error."""
    try:
        import mcp  # noqa: F401
    except ImportError as exc:
        raise MCPNotInstalledError(
            "MCP support requires the 'mcp' package, which is not "
            "installed. Install it with `pip install agentmeshai[mcp]` "
            "(or `pip install mcp` directly)."
        ) from exc
    return mcp


@dataclass
class MCPServerSettings:
    """One MCP server's connection settings (stdio transport only).

    Attributes:
        name: Identifies this server — used as the namespace prefix for
            every tool it contributes (``mcp__<name>__<tool>``) and in
            error messages.
        command: Executable to run, e.g. ``"npx"`` or ``"uvx"``.
        args: Arguments to that command.
        env: Extra environment variables for the server process. Merged
            over the current process's environment by the transport, not
            replacing it.
        cwd: Working directory for the server process. Defaults to the
            current process's if omitted.
        trusted: Whether this server's tools are exempt from the
            approval gate. **Default false** — every tool an untrusted
            server contributes is added to the agent's
            `requires_approval_for`, independent of any other autonomy
            flag (e.g. chat mode's `--auto-approve`, which only concerns
            `apply_patch`): an external server neither this framework
            nor its author vetted is a different trust decision than
            "auto-approve my own file edits," and the two are kept
            separate on purpose. Set true only for a server you have
            actually reviewed.
    """

    name: str
    command: str
    args: list[str] = field(default_factory=list)
    env: Optional[dict[str, str]] = None
    cwd: Optional[str] = None
    trusted: bool = False


@dataclass
class MCPSettings:
    """Config-driven set of MCP servers to connect to.

    Attributes:
        servers: Server settings by name.
    """

    servers: dict[str, MCPServerSettings] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MCPSettings":
        """Build settings from a plain dict (the shape :meth:`from_file` loads).

        Args:
            data: A mapping with a ``servers`` key: server name to a dict
                of :class:`MCPServerSettings` fields (``command`` required;
                ``args``, ``env``, ``cwd``, ``trusted`` optional).

        Returns:
            The parsed settings.
        """
        servers = {
            name: MCPServerSettings(name=name, **cfg)
            for name, cfg in data.get("servers", {}).items()
        }
        return cls(servers=servers)

    @classmethod
    def from_file(cls, path: Union[str, Path]) -> "MCPSettings":
        """Load settings from a JSON file.

        Args:
            path: JSON file shaped like::

                {
                  "servers": {
                    "filesystem": {
                      "command": "npx",
                      "args": ["-y", "@modelcontextprotocol/server-filesystem", "/tmp/allowed"],
                      "trusted": false
                    }
                  }
                }

        Returns:
            The parsed settings.
        """
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def _extract_result(call_result: Any) -> Any:
    """Translate a `CallToolResult`'s content into a plain return value.

    Prefers `structuredContent` when the server provided it — the
    protocol's own higher-fidelity, machine-readable option — falling
    back to joining every `TextContent` block's text. A non-text block
    (image/audio/embedded resource) has no text representation this
    framework's tool results support, so it becomes a short placeholder
    rather than silently vanishing or bloating the conversation with
    inline binary data.
    """
    if call_result.structuredContent is not None:
        return call_result.structuredContent

    parts: list[str] = []
    for block in call_result.content:
        if block.type == "text":
            parts.append(block.text)
        else:
            parts.append(f"[{block.type} content omitted — not rendered as text]")
    return "\n".join(parts)


class MCPServerConnection:
    """One long-lived connection to one MCP server, over stdio.

    A background thread owns an asyncio event loop and the connection's
    entire lifetime — spawning the server process, the protocol
    handshake, listing tools, and every subsequent tool call all happen
    on that loop. Every public method here is a plain synchronous call
    from any other thread; each one schedules its async counterpart onto
    the background loop and blocks for the result.

    Attributes:
        settings: This connection's server settings.
        tools: Tools the server reported, populated by :meth:`connect`.
    """

    def __init__(
        self,
        settings: MCPServerSettings,
        *,
        startup_timeout: float = DEFAULT_STARTUP_TIMEOUT_SECONDS,
        call_timeout: Optional[float] = DEFAULT_CALL_TIMEOUT_SECONDS,
    ) -> None:
        """Create a connection. Does not start it — call :meth:`connect`.

        Args:
            settings: The server to connect to.
            startup_timeout: Seconds to wait for the server to start,
                initialize, and list its tools before giving up.
            call_timeout: Seconds to wait for one tool call to finish.
                `None` (the default) waits indefinitely.
        """
        self.settings = settings
        self.tools: list["Tool"] = []
        self._startup_timeout = startup_timeout
        self._call_timeout = call_timeout

        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None
        self._session: Optional["ClientSession"] = None
        self._stop_event: Optional[asyncio.Event] = None
        self._ready = threading.Event()
        self._startup_error: Optional[BaseException] = None

    def connect(self) -> list["Tool"]:
        """Start the server, complete the handshake, and list its tools.

        Returns:
            The tools this server reports (also available as :attr:`tools`
            afterwards).

        Raises:
            MCPNotInstalledError: If the ``mcp`` package isn't installed.
            MCPConnectionError: If the server doesn't start and report its
                tools within `startup_timeout`, or fails during the
                handshake.
        """
        _import_mcp()  # fail fast, before spawning a thread, if not installed

        self._thread = threading.Thread(
            target=self._run_loop, name=f"mcp-{self.settings.name}", daemon=True
        )
        self._thread.start()

        if not self._ready.wait(timeout=self._startup_timeout):
            raise MCPConnectionError(
                f"MCP server {self.settings.name!r} did not start and list "
                f"its tools within {self._startup_timeout}s."
            )
        if self._startup_error is not None:
            raise MCPConnectionError(
                f"MCP server {self.settings.name!r} failed to start: "
                f"{self._startup_error}"
            ) from self._startup_error
        return self.tools

    def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        """Call one of this server's tools and return its result.

        Args:
            name: Tool name, exactly as the server reported it (not the
                ``mcp__<server>__<tool>`` name it's registered under).
            arguments: Arguments to call it with.

        Returns:
            `structuredContent` if the server provided it, else every
            `TextContent` block's text joined with newlines.

        Raises:
            MCPToolError: If the server reports the call itself failed
                (`CallToolResult.isError`).
            MCPConnectionError: If this connection was never established
                or has already been closed.
        """
        if self._session is None or self._loop is None:
            raise MCPConnectionError(
                f"MCP server {self.settings.name!r} is not connected — "
                f"call connect() first, or it may have already been closed."
            )

        future = asyncio.run_coroutine_threadsafe(
            self._session.call_tool(name, arguments), self._loop
        )
        result = future.result(timeout=self._call_timeout)

        if result.isError:
            raise MCPToolError(
                _extract_result(result)
                or f"MCP tool {name!r} on server {self.settings.name!r} "
                f"reported an error with no message."
            )
        return _extract_result(result)

    def close(self) -> None:
        """Stop the background connection.

        Safe to call more than once, and safe to call even if
        :meth:`connect` never succeeded.
        """
        if self._loop is not None and self._thread is not None and self._thread.is_alive():
            loop = self._loop

            def _signal_stop() -> None:
                if self._stop_event is not None and not self._stop_event.is_set():
                    self._stop_event.set()

            loop.call_soon_threadsafe(_signal_stop)

        if self._thread is not None:
            self._thread.join(timeout=_SHUTDOWN_TIMEOUT_SECONDS)

    def __enter__(self) -> "MCPServerConnection":
        self.connect()
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()

    # -- background thread --------------------------------------------------

    def _run_loop(self) -> None:
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        try:
            self._loop.run_until_complete(self._session_main())
        finally:
            self._loop.close()

    async def _session_main(self) -> None:
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client
        from mcp.types import Implementation

        self._stop_event = asyncio.Event()
        params = StdioServerParameters(
            command=self.settings.command,
            args=list(self.settings.args),
            env=self.settings.env,
            cwd=self.settings.cwd,
        )
        try:
            async with stdio_client(params) as (read, write):
                async with ClientSession(
                    read,
                    write,
                    client_info=Implementation(
                        name=_CLIENT_NAME, version=_CLIENT_VERSION
                    ),
                ) as session:
                    await asyncio.wait_for(
                        session.initialize(), timeout=self._startup_timeout
                    )
                    listed = await asyncio.wait_for(
                        session.list_tools(), timeout=self._startup_timeout
                    )
                    self.tools = list(listed.tools)
                    self._session = session
                    self._ready.set()
                    await self._stop_event.wait()
        except Exception as exc:  # noqa: BLE001 - surfaced via connect()
            self._startup_error = exc
            self._ready.set()
        finally:
            self._session = None


class MCPToolset:
    """Every tool from every configured MCP server, ready to register.

    Owns one :class:`MCPServerConnection` per configured server.
    Connecting is eager and fails loud: if any server can't start, the
    whole toolset fails to connect rather than silently offering fewer
    tools than configured — the same "never silently degrade" choice the
    model router's provider refusals make.

    Attributes:
        settings: The servers this toolset connects to.
        gated_tool_names: Registered tool names (``mcp__<server>__<tool>``)
            from every server *not* marked `trusted` — merge this into
            `AgentConfig.requires_approval_for`. Populated by
            :meth:`connect`, empty before it's called. Computed once
            there (not in :meth:`register`) precisely so it doesn't
            depend on — or grow with — how many times :meth:`register` is
            called: a caller registering the same toolset onto several
            different registries (fix mode's `run_fix`, one fresh registry
            per finding, reusing one connected toolset across all of
            them) gets the same, correct list every time.
    """

    def __init__(
        self,
        settings: MCPSettings,
        *,
        startup_timeout: float = DEFAULT_STARTUP_TIMEOUT_SECONDS,
        call_timeout: Optional[float] = DEFAULT_CALL_TIMEOUT_SECONDS,
    ) -> None:
        """Create a toolset. Does not connect — call :meth:`connect`.

        Args:
            settings: Servers to connect to.
            startup_timeout: Passed to every :class:`MCPServerConnection`.
            call_timeout: Passed to every :class:`MCPServerConnection`.
        """
        self.settings = settings
        self.gated_tool_names: list[str] = []
        self._startup_timeout = startup_timeout
        self._call_timeout = call_timeout
        self._connections: dict[str, MCPServerConnection] = {}

    def connect(self) -> None:
        """Connect to every configured server.

        Raises:
            MCPNotInstalledError: If the ``mcp`` package isn't installed.
            MCPConnectionError: If any server fails to start. Servers
                already connected before the failure are closed again
                before this propagates — a partially-connected toolset is
                never left dangling.
        """
        try:
            for name, server_settings in self.settings.servers.items():
                connection = MCPServerConnection(
                    server_settings,
                    startup_timeout=self._startup_timeout,
                    call_timeout=self._call_timeout,
                )
                connection.connect()
                self._connections[name] = connection
                if not server_settings.trusted:
                    self.gated_tool_names.extend(
                        f"mcp__{name}__{tool.name}" for tool in connection.tools
                    )
        except Exception:
            self.close()
            raise

    def register(self, registry: ToolRegistry, *, replace: bool = False) -> None:
        """Register every connected server's tools onto ``registry``.

        Each tool is registered as ``mcp__<server_name>__<tool_name>`` —
        namespaced so two servers can never collide with each other, and
        visibly distinct from this framework's own tools in logs and in
        an approval prompt. Safe to call more than once, against
        different registries — it never mutates :attr:`gated_tool_names`
        (that's computed once, by :meth:`connect`).

        Args:
            registry: Registry to register into.
            replace: Passed through to ``registry.register`` — a
                collision with an existing name (this framework's own
                tools, or another already-registered MCP tool) is a
                naming conflict worth surfacing loudly by default, not
                silently shadowing one or the other.
        """
        for server_name, connection in self._connections.items():
            for tool in connection.tools:
                registered_name = f"mcp__{server_name}__{tool.name}"
                input_schema = tool.inputSchema or {}
                registry.register(
                    ToolSchema(
                        name=registered_name,
                        description=(
                            tool.description
                            or f"Tool {tool.name!r} from MCP server {server_name!r}."
                        ),
                        params=dict(input_schema.get("properties", {})),
                        required=list(input_schema.get("required", [])),
                    ),
                    _make_tool_caller(connection, tool.name),
                    replace=replace,
                )

    def close(self) -> None:
        """Close every connection. Safe to call more than once."""
        for connection in self._connections.values():
            connection.close()
        self._connections.clear()

    def __enter__(self) -> "MCPToolset":
        self.connect()
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()


def _make_tool_caller(connection: MCPServerConnection, tool_name: str):
    """Build the plain function `ToolRegistry.register` needs.

    A closure rather than a bound method or `functools.partial` on
    `connection.call_tool` for one concrete reason: the tool the agent
    loop calls takes keyword arguments matching the MCP tool's own
    parameter names (`func(**params)`, per `SafeToolExecutor`), while
    `MCPServerConnection.call_tool` takes a single `arguments` dict — this
    is the adapter between the two calling conventions.
    """

    def call(**arguments: Any) -> Any:
        return connection.call_tool(tool_name, arguments)

    call.__name__ = tool_name
    return call
