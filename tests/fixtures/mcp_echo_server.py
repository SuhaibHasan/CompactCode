"""A tiny real MCP server, used only as a test fixture.

Run as a subprocess over stdio by tests/test_mcp_integration.py's
end-to-end cases — a genuine MCP server and a genuine client connection,
not a mock of the protocol. Deliberately minimal: three tools, enough to
exercise a normal call, a structured result, and a tool-reported error.
"""

from __future__ import annotations

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("echo-test-server")


@mcp.tool()
def echo(text: str) -> str:
    """Return the given text unchanged."""
    return text


@mcp.tool()
def add(a: int, b: int) -> int:
    """Return the sum of two integers."""
    return a + b


@mcp.tool()
def always_fails(message: str) -> str:
    """Always raises, so the client sees an MCP-level tool error."""
    raise ValueError(message)


if __name__ == "__main__":
    mcp.run(transport="stdio")
