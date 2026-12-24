# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
# ════════════════════════════════════════════════════════════════════════
# Kailash SDK Textbook — Agents / Delegate with Tools & Events
# ════════════════════════════════════════════════════════════════════════
# OBJECTIVE: Use Delegate with tool registration and event handling patterns
# LEVEL: Basic
# PARITY: Equivalent — Rust has DelegateEngine with same tool/event model
# VALIDATES: ToolRegistry, ToolDef, Delegate tool integration, event stream,
#            tool errors, budget properties
#
# No API key is needed. With a key and DEFAULT_LLM_MODEL set, section 10
# also makes one short live run.
#
# Run: uv run python textbook/python/04-agents/01_delegate.py
# ════════════════════════════════════════════════════════════════════════
"""

from __future__ import annotations

import asyncio
import json
import os

from dotenv import load_dotenv

load_dotenv()

from kaizen_agents import Delegate
from kaizen_agents.delegate import (
    BudgetExhausted,
    DelegateEvent,
    ErrorEvent,
    TextDelta,
    ToolCallEnd,
    ToolCallStart,
    TurnComplete,
)
from kaizen_agents.delegate.adapters import StreamEvent, get_adapter_for_model
from kaizen_agents.delegate.loop import ToolDef, ToolRegistry

# "offline-demo" is only a label for when no model is configured.
model = os.environ.get("DEFAULT_LLM_MODEL", "offline-demo")

# ── 1. ToolRegistry — create and register tools ───────────────────────
# ToolRegistry holds tools the Delegate can call. Each tool has:
#   - name: unique identifier used in function calling
#   - description: human-readable description for the model
#   - parameters: JSON Schema for the tool's arguments
#   - executor: async callable that performs the action

registry = ToolRegistry()

assert isinstance(registry, ToolRegistry)
assert len(registry.tool_names) == 0, "Fresh registry is empty"


# Define an async executor function (tools are always async).
# To keep this tutorial self-contained, our "files" live in a dictionary.
FILES = {"app.py": "print('hello')"}


async def read_file_executor(path: str) -> str:
    """Return the contents of a file."""
    if path not in FILES:
        raise FileNotFoundError(path)
    return FILES[path]


# Register the tool with name, description, schema, and executor
registry.register(
    name="read_file",
    description="Read a file from the filesystem",
    parameters={
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Path to the file"},
        },
        "required": ["path"],
    },
    executor=read_file_executor,
)

assert registry.has_tool("read_file"), "Tool was registered"
assert not registry.has_tool("nonexistent"), "Unknown tool not found"
assert registry.tool_names == ["read_file"]

# ── 2. Multiple tool registration ─────────────────────────────────────
# Real agents typically have many tools. Each follows the same pattern.


async def search_executor(query: str, max_results: int = 5) -> str:
    """Return the names of files that contain the query."""
    hits = [name for name, text in FILES.items() if query in text]
    return ", ".join(hits[:max_results]) or "no matches"


registry.register(
    name="search",
    description="Search for information in the codebase",
    parameters={
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Search query"},
            "max_results": {
                "type": "integer",
                "description": "Max results",
                "default": 5,
            },
        },
        "required": ["query"],
    },
    executor=search_executor,
)

assert len(registry.tool_names) == 2
assert "search" in registry.tool_names

# ── 3. OpenAI function-calling format ──────────────────────────────────
# ToolRegistry converts tools to the OpenAI function-calling format
# expected by LLM APIs. This is the wire format the model sees.

openai_tools = registry.get_openai_tools()
assert len(openai_tools) == 2

first_tool = openai_tools[0]
assert first_tool["type"] == "function"
assert "function" in first_tool
assert first_tool["function"]["name"] == "read_file"
assert "parameters" in first_tool["function"]

# ── 4. ToolDef — individual tool definition ────────────────────────────
# ToolDef is the dataclass that holds a single tool's metadata.

tool_def = ToolDef(
    name="write_file",
    description="Write content to a file",
    parameters={
        "type": "object",
        "properties": {
            "path": {"type": "string"},
            "content": {"type": "string"},
        },
        "required": ["path", "content"],
    },
)

assert tool_def.name == "write_file"
openai_format = tool_def.to_openai_format()
assert openai_format["type"] == "function"
assert openai_format["function"]["name"] == "write_file"

# ── 5. Delegate with tool registry ────────────────────────────────────
# Pass the ToolRegistry to the Delegate. During a run the model decides
# which tool to call. The Delegate executes it, gives the result back to the
# model, and repeats until the model answers with text only.
#
# Pass a ToolRegistry, not a list of tool names. A list of names does not
# add any tools.
#
# A Delegate reaches its model through an adapter. Here we write one that
# replays fixed replies, so the tutorial needs no network and no API key.


class ScriptedAdapter:
    """Replays fixed replies in order. It stands in for a real model."""

    def __init__(self, replies: list) -> None:
        self.replies = list(replies)
        self.messages: list[dict] = []  # What the model was last sent

    async def stream_chat(self, messages, tools=None, **options):
        self.messages = list(messages)
        reply = self.replies.pop(0)
        usage = {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}
        if isinstance(reply, str):  # A text answer
            yield StreamEvent(event_type="text_delta", content=reply, delta_text=reply)
            yield StreamEvent(event_type="done", content=reply, usage=usage)
        else:  # A tool call: (call_id, tool name, arguments)
            call_id, name, arguments = reply
            call = {
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(arguments)},
            }
            yield StreamEvent(event_type="tool_call_start", tool_calls=[call])
            yield StreamEvent(event_type="done", tool_calls=[call], usage=usage)


adapter = ScriptedAdapter(
    [
        ("call_001", "read_file", {"path": "app.py"}),
        ("call_002", "read_file", {"path": "missing.py"}),
        "app.py prints hello. missing.py does not exist.",
    ]
)

delegate_with_tools = Delegate(
    model=model,
    adapter=adapter,
    tools=registry,
    system_prompt="You are a code reviewer. Use the available tools.",
    budget_usd=5.0,
)

assert delegate_with_tools.tool_registry is registry
assert delegate_with_tools.tool_registry.has_tool("read_file")
assert delegate_with_tools.tool_registry.has_tool("search")
assert delegate_with_tools.budget_remaining == 5.0

# ── 6. Event type system (pattern matching) ────────────────────────────
# Delegate.run() yields typed events. Consumers match on type rather
# than parsing raw strings. This is the complete event hierarchy:
#
#   DelegateEvent (base)
#   +-- TextDelta          text from the model (streaming)
#   +-- ToolCallStart      a tool invocation has begun
#   +-- ToolCallEnd        a tool invocation has completed
#   +-- TurnComplete       the model finished responding
#   +-- BudgetExhausted    budget cap exceeded
#   +-- ErrorEvent         an error occurred

# All events carry event_type discriminator and monotonic timestamp
td = TextDelta(text="Hello")
assert td.event_type == "text_delta"
assert td.text == "Hello"
assert td.timestamp > 0, "Monotonic timestamp is always positive"

tcs = ToolCallStart(call_id="call_001", name="read_file")
assert tcs.event_type == "tool_call_start"
assert tcs.call_id == "call_001"
assert tcs.name == "read_file"

tce = ToolCallEnd(call_id="call_001", name="read_file", result="file contents")
assert tce.event_type == "tool_call_end"
assert tce.result == "file contents"
assert tce.error == "", "No error by default"

tc = TurnComplete(
    text="Analysis complete", usage={"prompt_tokens": 100, "completion_tokens": 50}
)
assert tc.event_type == "turn_complete"
assert tc.usage["prompt_tokens"] == 100

be = BudgetExhausted(budget_usd=5.0, consumed_usd=5.01)
assert be.event_type == "budget_exhausted"
assert be.consumed_usd > be.budget_usd

err = ErrorEvent(error="Connection timeout", details={"exception_type": "TimeoutError"})
assert err.event_type == "error"
assert err.details["exception_type"] == "TimeoutError"

# ── 7. Event stream pattern (how to consume) ──────────────────────────
# Match on the event type. This is the same code you use with a real model.


async def review(agent: Delegate, prompt: str) -> list[DelegateEvent]:
    """Show each event of a run and return them all."""
    events = []
    async for event in agent.run(prompt):
        events.append(event)
        match event:
            case TextDelta(text=text):
                print(text, end="")
            case ToolCallStart(name=name):
                print(f"[tool {name}]")
            case ToolCallEnd(result=result):
                print(f"[result {result}]")
            case TurnComplete(usage=usage):
                print(f"\nTokens: {usage['total_tokens']}")
            case BudgetExhausted():
                print("Budget exceeded")
            case ErrorEvent(error=error):
                print(f"Error: {error}")
    return events


print("The next run asks for a missing file on purpose, so an error is logged.")
events = asyncio.run(review(delegate_with_tools, "Review app.py and missing.py"))

assert [e.event_type for e in events] == [
    "tool_call_start",
    "tool_call_end",
    "tool_call_start",
    "tool_call_end",
    "text_delta",
    "turn_complete",
]

first_end = events[1]
assert first_end.call_id == "call_001"
assert first_end.result == "print('hello')", "The tool's return value"

# ── 8. Tool execution error handling ───────────────────────────────────
# An exception inside a tool does not stop the run. The Delegate turns it
# into a small JSON error, and the model sees it like any other result. The
# model can then recover, as in the scripted answer above.
#
# So look for an "error" key in the result. The separate `error` field is
# filled only when the execution itself was interrupted.

failed_end = events[3]
assert failed_end.error == ""
assert json.loads(failed_end.result) == {
    "error": "Tool 'read_file' failed with FileNotFoundError"
}

# The model received that same text as a "tool" message
assert adapter.messages[-1]["role"] == "tool"
assert adapter.messages[-1]["content"] == failed_end.result

# ── 9. Budget tracking with tool-using Delegate ───────────────────────
# This run called the model 3 times: two tool requests and one answer.
# Each model call uses tokens (120 here). Running a tool does not.
# The cost is added when the whole run has finished.
#
# Use a new Delegate for each task. When you reuse one, every run adds the
# tokens of all earlier runs again, so the estimate becomes too high. But a
# new Delegate starts at zero, so its budget does not know what earlier tasks
# cost. Keep your own total (see 03-kaizen/05_cost_tracking.py, section 6).

assert events[-1].usage["total_tokens"] == 3 * 120
assert delegate_with_tools.budget_usd == 5.0
assert 0.0 < delegate_with_tools.consumed_usd < 5.0
assert delegate_with_tools.budget_remaining < 5.0

# ── 10. The same Delegate with a real model ───────────────────────────
# get_adapter_for_model() picks the provider from the model name and reads
# its API key from the environment. Always pass the adapter: without one,
# Delegate uses the OpenAI adapter for every model name.

live_model = os.environ.get("DEFAULT_LLM_MODEL", "")
key_names = ["OPENAI_API_KEY"]
if live_model.startswith("claude-"):
    key_names = ["ANTHROPIC_API_KEY"]
elif live_model.startswith("gemini-"):
    key_names = ["GOOGLE_API_KEY", "GEMINI_API_KEY"]

if live_model and any(os.environ.get(name) for name in key_names):
    live = Delegate(
        model=live_model,
        adapter=get_adapter_for_model(live_model),
        tools=registry,
        system_prompt="You are a code reviewer. Use the available tools.",
        max_turns=5,
        budget_usd=0.10,
    )
    asyncio.run(review(live, "In one sentence, what does app.py do?"))
else:
    print("Live call skipped: set DEFAULT_LLM_MODEL and its API key in .env to try it.")

print("PASS: 04-agents/01_delegate")
