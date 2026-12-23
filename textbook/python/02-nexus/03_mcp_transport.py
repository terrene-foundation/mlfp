# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
# ════════════════════════════════════════════════════════════════════════
# Kailash SDK Textbook — Nexus / MCP Transport
# ════════════════════════════════════════════════════════════════════════
# OBJECTIVE: Configure MCP transport for AI agent integration
# LEVEL: Intermediate
# PARITY: Full — Rust has MCPTransport with same namespace/port pattern
# VALIDATES: MCPTransport, MCP tool registration, Transport ABC
#
# Run: uv run python textbook/python/02-nexus/03_mcp_transport.py
# ════════════════════════════════════════════════════════════════════════
"""

from nexus.transports import MCPTransport, Transport

# ── 1. MCPTransport overview ──────────────────────────────────────
# MCPTransport registers Nexus handlers as MCP tools via FastMCP.
# AI agents can call these tools over the MCP protocol. The transport
# runs in a background thread with its own event loop, matching the MCP
# server's async requirements.

assert issubclass(MCPTransport, Transport)

# ── 2. Create an MCPTransport ─────────────────────────────────────
# Key parameters:
#   port:        WebSocket port for MCP server (default 3001)
#   namespace:   Tool name prefix to avoid collisions (default "nexus")
#   server_name: FastMCP server identity (default "kailash-nexus")

mcp = MCPTransport(
    port=4001,
    namespace="myapp",
    server_name="my-nexus-service",
)

assert isinstance(mcp, MCPTransport)
assert isinstance(mcp, Transport)

# ── 3. Inspect transport properties ───────────────────────────────
# MCPTransport identifies itself as "mcp".

assert mcp.name == "mcp"
assert mcp.port == 4001
assert mcp.is_running is False

# Before start(), no FastMCP server exists.
assert mcp._server is None

# ── 4. Tool naming convention ─────────────────────────────────────
# When a handler named "greet" is registered, MCPTransport creates
# an MCP tool named "{namespace}_{handler_name}".
# With namespace="myapp", the tool becomes "myapp_greet".
#
# This prevents collisions when multiple Nexus instances serve
# different tools through the same MCP platform.

assert mcp._namespace == "myapp"

# ── 5. Health check ───────────────────────────────────────────────
# Like all transports, MCPTransport provides health_check().

health = mcp.health_check()

assert health["transport"] == "mcp"
assert health["running"] is False
assert health["port"] == 4001
assert health["server"] is False  # No FastMCP server yet

# ── 6. MCPTransport with default namespace ────────────────────────
# The default namespace is "nexus", so a handler called "add"
# becomes the MCP tool "nexus_add".

mcp_default = MCPTransport()

assert mcp_default.port == 3001
assert mcp_default._namespace == "nexus"
assert mcp_default._server_name == "kailash-nexus"

# ── 7. Adding MCPTransport to Nexus ───────────────────────────────
# Nexus creates a built-in MCP server on mcp_port (default 3001). This is
# the server that agents reach after app.start(). Its tool names are the
# plain workflow names, with no prefix. It has no login check, so keep that
# port closed to other machines.
#
# app.add_transport() adds a transport to a list inside Nexus. In this
# version, that is all it does for MCPTransport:
#   - app.start() does not start the added transport.
#   - A new handler is not passed on to it.
#   - app.stop() does not call its stop().
# To see this for ourselves, we use an MCPTransport that notes each call.

import asyncio

from nexus import Nexus


class RecordingMCPTransport(MCPTransport):
    """An MCPTransport that notes each call it gets from Nexus."""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.calls: list[str] = []

    async def start(self, registry) -> None:
        self.calls.append("start")

    async def stop(self) -> None:
        self.calls.append("stop")

    def on_handler_registered(self, handler_def) -> None:
        self.calls.append("on_handler_registered")


app = Nexus(api_port=8000, enable_durability=False)
custom_mcp = RecordingMCPTransport(port=5001, namespace="tutorial")
result = app.add_transport(custom_mcp)

assert result is app  # add_transport() returns the app, so calls can be chained
assert custom_mcp in app._transports

# ── 8. The built-in MCP server serves your handlers ───────────────
# Register a handler. Then ask the built-in server for its tool list. This
# is the answer that an agent gets when it sends "tools/list".


@app.handler("greet", description="Greet a user")
async def greet(name: str) -> dict:
    return {"message": f"Hello, {name}!"}


reply = asyncio.run(app._mcp_server._handle_list_tools({}, request_id=1))
tool_names = [tool["name"] for tool in reply["result"]["tools"]]

assert tool_names == ["greet"]  # Plain name, not "tutorial_greet"
assert custom_mcp.calls == []  # The added transport was not told

# In this version, the built-in server passes an agent's arguments as one
# dict named "parameters". So a tool call to "greet", which expects "name",
# fails. If "name" had a default value, the tool would run but ignore what
# the agent sent. A handler for agents must take "parameters: dict".
#
# Nexus reads the type "dict" from the function. The line "from __future__
# import annotations" turns that type into plain text, and the call then
# fails. So this file does not have that line.


@app.handler("greet_agent", description="Greet a user, for agents")
async def greet_agent(parameters: dict) -> dict:
    return {"message": f"Hello, {parameters['name']}!"}


def call_tool(name: str) -> dict:
    """Return the built-in server's answer to a "tools/call" request."""
    request = {"name": name, "arguments": {"name": "Ada"}}
    return asyncio.run(app._mcp_server._handle_call_tool(request, request_id=2))


assert (
    "Required parameter 'name' not provided" in call_tool("greet")["error"]["message"]
)
assert "Hello, Ada!" in call_tool("greet_agent")["result"]["content"][0]["text"]

# Now call app.start(). Normally it opens two ports and waits. Here we
# replace the two functions that open the ports, so that they only write
# down their name. Then we can see which servers app.start() really starts.

servers_started: list[str] = []
app._mcp_server.run = lambda: servers_started.append("built-in MCP")
app._http_transport.run_blocking = lambda host: servers_started.append("HTTP")

app.start()
app._mcp_thread.join(timeout=10)
app.stop()

assert sorted(servers_started) == ["HTTP", "built-in MCP"]
assert custom_mcp.calls == []  # Never started, and never stopped

# If you need an MCPTransport, your own code must call its start() and
# stop(), and on_handler_registered() for each handler you add later. It
# also needs the fastmcp package and a port that nothing else uses. For
# most apps, use the built-in server.

# ── 9. Background thread architecture ─────────────────────────────
# MCPTransport runs the FastMCP server in a daemon thread with its
# own asyncio event loop. This is because the main thread is blocked
# by uvicorn (HTTP), so MCP needs its own loop.
#
# Thread lifecycle, when you call these methods:
#   start() -> creates FastMCP, registers tools, spawns thread
#   stop()  -> signals the loop to stop, joins the thread (5s timeout)
#
# The daemon flag ensures the thread dies with the process.

assert mcp._thread is None  # No thread until start() is called

# ── 10. Key concepts ──────────────────────────────────────────────
# - MCPTransport registers handlers as MCP tools for AI agents
# - Tool names are "{namespace}_{handler_name}" to avoid collisions
# - Runs in a background daemon thread with its own event loop
# - The built-in MCP server on mcp_port (default 3001) serves your handlers
# - Handlers for agents take one argument, parameters: dict
# - app.add_transport() lists a transport, but app.start() does not start it
# - health_check() reports transport status
# - on_handler_registered() adds one tool, but Nexus does not call it
# - NOTE: The start() call above opened no ports. A real one blocks.

print("PASS: 02-nexus/03_mcp_transport")
