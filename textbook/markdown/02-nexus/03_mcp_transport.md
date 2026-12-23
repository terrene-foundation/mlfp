# Chapter 3: MCP Transport

## Overview

The MCP (Model Context Protocol) transport enables AI agents to interact with Nexus handlers as MCP tools. When registered, each handler becomes an MCP tool that agents can invoke directly. This chapter covers `MCPTransport` configuration, the tool naming convention, the background thread architecture, and which MCP server your Nexus application really uses. MCP is the bridge between your workflows and the AI agent ecosystem.

## Prerequisites

- Completed Chapters 1-2 (Nexus basics, HTTP transport)
- Understanding of the Transport ABC
- Conceptual familiarity with MCP (Model Context Protocol)

## Concepts

### What Is MCP Transport?

MCPTransport registers Nexus handlers as MCP tools via FastMCP. AI agents can call these tools over the MCP protocol, enabling them to use your workflows as capabilities.

### Tool Naming Convention

When a handler named `"greet"` is registered, MCPTransport creates an MCP tool named `"{namespace}_{handler_name}"`. With the default namespace `"nexus"`, the tool becomes `"nexus_greet"`. This namespace prevents collisions when multiple Nexus instances serve tools through the same MCP platform.

### Background Thread Architecture

MCPTransport runs the FastMCP server in a **daemon thread** with its own asyncio event loop. This is necessary because the main thread is blocked by uvicorn (HTTP), so MCP needs its own loop. When you call these methods:

1. `start()` -- creates FastMCP, registers tools, spawns daemon thread
2. `stop()` -- signals the loop to stop, joins the thread (5s timeout)

The daemon flag ensures the thread dies with the process.

### Built-In MCP Server and MCPTransport

Nexus always creates a built-in MCP server. This is the server that agents reach. It listens on `mcp_port` (default 3001) once you call `app.start()`. Its tool names are the plain workflow names, such as `"greet"`. It has no login check, so keep that port closed to other machines (see Chapter 6).

`MCPTransport` is a separate MCP server whose tool names have a namespace prefix. You can add one with `app.add_transport(MCPTransport(...))`, but in this version that only puts it in a list inside Nexus:

- `app.start()` does not start it.
- A new handler is not passed on to it.
- `app.stop()` does not call its `stop()`.

To use one, your own code must call its `start()` and `stop()`, and `on_handler_registered()` for each handler you add later. For most apps, use the built-in server. `MCPTransport` also needs the `fastmcp` package (`pip install fastmcp`). If `fastmcp` is missing, `start()` writes a log message and the transport does not run, so check `mcp.is_running`.

Both use port 3001 by default. Give `MCPTransport` a different port.

## Key API

| Method / Property                        | Parameters                                                                           | Returns           | Description                                  |
| ---------------------------------------- | ------------------------------------------------------------------------------------ | ----------------- | -------------------------------------------- |
| `MCPTransport()`                         | `port: int = 3001`, `namespace: str = "nexus"`, `server_name: str = "kailash-nexus"` | `MCPTransport`    | Create an MCP transport                      |
| `mcp.name`                               | --                                                                                   | `str`             | Always returns `"mcp"`                       |
| `mcp.port`                               | --                                                                                   | `int`             | WebSocket port for MCP server                |
| `mcp.is_running`                         | --                                                                                   | `bool`            | Whether the transport is active              |
| `mcp._namespace`                         | --                                                                                   | `str`             | Tool name prefix                             |
| `mcp._server`                            | --                                                                                   | `FastMCP \| None` | The underlying FastMCP server                |
| `mcp._thread`                            | --                                                                                   | `Thread \| None`  | The daemon thread (None before start)        |
| `mcp.health_check()`                     | --                                                                                   | `dict`            | Transport health status                      |
| `mcp.on_handler_registered(handler_def)` | `handler_def: HandlerDef`                                                            | `None`            | Add one MCP tool; Nexus does not call it     |
| `app.add_transport(transport)`           | `transport: Transport`                                                               | `Nexus`           | List a transport in Nexus; does not start it |

## Code Walkthrough

### Step 1: Create an MCPTransport

```python
from nexus.transports import MCPTransport, Transport

mcp = MCPTransport(
    port=4001,
    namespace="myapp",
    server_name="my-nexus-service",
)

assert isinstance(mcp, MCPTransport)
assert isinstance(mcp, Transport)
assert mcp.name == "mcp"
assert mcp.port == 4001
assert mcp.is_running is False
assert mcp._server is None
```

Key parameters: `port` sets the WebSocket port (default 3001), `namespace` sets the tool name prefix, and `server_name` sets the FastMCP server identity.

### Step 2: Understand Tool Naming

```python
assert mcp._namespace == "myapp"
# Handler "greet" becomes MCP tool "myapp_greet"
```

The namespace prevents tool name collisions. If two Nexus instances both register a `"greet"` handler, namespaces `"app1"` and `"app2"` produce distinct tools `"app1_greet"` and `"app2_greet"`.

### Step 3: Default Configuration

```python
mcp_default = MCPTransport()

assert mcp_default.port == 3001
assert mcp_default._namespace == "nexus"
assert mcp_default._server_name == "kailash-nexus"
```

The defaults produce MCP tools like `"nexus_handler_name"`.

### Step 4: Add to Nexus

To see what Nexus does with an added transport, use an `MCPTransport` that notes each call it gets:

```python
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
app.add_transport(custom_mcp)

assert custom_mcp in app._transports
```

### Step 5: See What Really Serves MCP

Register a handler. Then ask the built-in server for its tool list. This is the answer that an agent gets when it sends `tools/list`:

```python
@app.handler("greet", description="Greet a user")
async def greet(name: str) -> dict:
    return {"message": f"Hello, {name}!"}

reply = asyncio.run(app._mcp_server._handle_list_tools({}, request_id=1))
tool_names = [tool["name"] for tool in reply["result"]["tools"]]

assert tool_names == ["greet"]  # Plain name, not "tutorial_greet"
assert custom_mcp.calls == []  # The added transport was not told
```

In this version, the built-in server passes an agent's arguments as one dict named `parameters`. So a tool call to `greet`, which expects `name`, fails. If `name` had a default value, the tool would run but ignore what the agent sent. A handler for agents must take `parameters: dict`:

```python
@app.handler("greet_agent", description="Greet a user, for agents")
async def greet_agent(parameters: dict) -> dict:
    return {"message": f"Hello, {parameters['name']}!"}


def call_tool(name: str) -> dict:
    """Return the built-in server's answer to a "tools/call" request."""
    request = {"name": name, "arguments": {"name": "Ada"}}
    return asyncio.run(app._mcp_server._handle_call_tool(request, request_id=2))


assert "Required parameter 'name' not provided" in call_tool("greet")["error"]["message"]
assert "Hello, Ada!" in call_tool("greet_agent")["result"]["content"][0]["text"]
```

Nexus reads the type `dict` from the function. Do not write `from __future__ import annotations` in that file: it turns the type into plain text, and the call then fails.

Now call `app.start()`. Normally it opens two ports and waits. Here we replace the two functions that open the ports, so that they only write down their name:

```python
servers_started: list[str] = []
app._mcp_server.run = lambda: servers_started.append("built-in MCP")
app._http_transport.run_blocking = lambda host: servers_started.append("HTTP")

app.start()
app._mcp_thread.join(timeout=10)
app.stop()

assert sorted(servers_started) == ["HTTP", "built-in MCP"]
assert custom_mcp.calls == []  # Never started, and never stopped
```

`app.start()` started the HTTP server and the built-in MCP server. It did not start the added transport.

### Step 6: Health Check

```python
health = mcp.health_check()

assert health["transport"] == "mcp"
assert health["running"] is False
assert health["port"] == 4001
assert health["server"] is False
```

## Common Mistakes

| Mistake                                                 | Problem                                    | Fix                                                                    |
| ------------------------------------------------------- | ------------------------------------------ | ---------------------------------------------------------------------- |
| Expecting prefixed tool names by default                | The built-in MCP server uses plain names   | Use the plain names, such as `"greet"`                                 |
| Expecting `app.start()` to start an added transport     | `add_transport()` only lists it            | Use the built-in MCP server, or start the transport in your own code   |
| Writing a handler for agents with named arguments       | The tool call fails, or ignores the values | Take one argument, `parameters: dict`                                  |
| Using the same namespace for multiple instances         | Tool name collisions                       | Use unique namespaces per Nexus instance                               |
| Forgetting the daemon thread runs a separate event loop | Shared async state issues                  | Keep MCP handler logic self-contained                                  |
| Using one port for two servers                          | Port conflict                              | Use different ports: HTTP 8000, built-in MCP 3001, `MCPTransport` 5001 |

## Exercises

1. **Namespace Design**: Create three `MCPTransport` instances with namespaces `"analytics"`, `"auth"`, and `"payments"`. For each, write out what the MCP tool name would be for a handler called `"process"`.

2. **Health Check Comparison**: Create both an `HTTPTransport` and an `MCPTransport`. Call `health_check()` on each and compare the returned dictionaries. What keys are shared? What keys are unique to each transport type?

3. **Multi-Transport Nexus**: Create a Nexus instance and add two `RecordingMCPTransport` instances from Step 4 with different ports and namespaces. Register a handler. Verify that both are in `app._transports`, and that neither got a call.

## Key Takeaways

- MCPTransport registers handlers as MCP tools for AI agents.
- Tool names follow the pattern `"{namespace}_{handler_name}"` to avoid collisions.
- The transport runs in a background daemon thread with its own event loop.
- The built-in MCP server serves your handlers, with plain tool names.
- A handler for agents takes one argument, `parameters: dict`.
- `app.add_transport()` lists a transport, but `app.start()` does not start it.
- `health_check()` reports transport status for monitoring.
- `on_handler_registered()` adds one tool to a running transport, but Nexus does not call it for you.

## Next Chapter

[Chapter 4: SSE Transport](04_sse_transport.md) -- Configure Server-Sent Events for real-time event streaming from the Nexus EventBus.
