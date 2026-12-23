# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
# ════════════════════════════════════════════════════════════════════════
# Kailash SDK Textbook — Core / Custom Nodes
# ════════════════════════════════════════════════════════════════════════
# OBJECTIVE: Create custom nodes by subclassing Node and using @register_node
# LEVEL: Intermediate
# PARITY: Equivalent — Python uses class + @register_node decorator;
#         Rust uses impl Node for T trait (DIV-014: from_function/from_class
#         not applicable to Rust)
# VALIDATES: Node subclass, get_parameters(), get_output_schema(), run(),
#            execute(), @register_node(), AsyncNode, async_run()
#
# Run: uv run python textbook/python/00-core/03_custom_nodes.py
# ════════════════════════════════════════════════════════════════════════
"""

from __future__ import annotations

import asyncio
from typing import Any

from kailash import LocalRuntime, Node, NodeParameter, WorkflowBuilder
from kailash.nodes import NodeRegistry
from kailash.nodes.base import register_node
from kailash.nodes.base_async import AsyncNode
from kailash.sdk_exceptions import NodeValidationError
from kailash.security import SecurityConfig, set_security_config

# ── Setup: memory limit ─────────────────────────────────────────────
# PythonCodeNode limits memory to 512 MB by default. On Linux the limit
# covers the whole Python program, and the data libraries the SDK loads
# already reserve more than that. Without a higher limit, a small workflow
# can stop with a MemoryError. Set it once, before you run a workflow.

set_security_config(SecurityConfig(memory_limit=64 * 1024**3))  # 64 GB

# ── 1. Define a custom Node by subclassing ──────────────────────────
# Every custom node must:
#   - Inherit from Node
#   - Implement get_parameters(): the inputs the node accepts
#   - Implement run(): the work, returning a dict of outputs
# It can also implement get_output_schema() to describe its outputs.
#
# @register_node() adds the class to the NodeRegistry, so workflows can
# refer to it by name. Note the brackets: register_node() is a call.


@register_node()
class UpperCaseNode(Node):
    """Converts text to uppercase."""

    def get_parameters(self) -> dict[str, NodeParameter]:
        return {
            "text": NodeParameter(
                name="text",
                type=str,
                description="Input text to transform",
                required=True,
            )
        }

    def get_output_schema(self) -> dict[str, NodeParameter]:
        return {
            "result": NodeParameter(
                name="result",
                type=str,
                description="Uppercased text",
            )
        }

    def run(self, **kwargs: Any) -> dict[str, Any]:
        """Return the input text in uppercase."""
        return {"result": kwargs["text"].upper()}


# Create the node and look at what it declares
node = UpperCaseNode()
assert isinstance(node, Node)
assert "text" in node.get_parameters()
assert "result" in node.get_output_schema()

# The SDK fills in the metadata: class name and docstring
assert node.metadata.name == "UpperCaseNode"
assert node.metadata.description == "Converts text to uppercase."

# Test the node on its own. You write run(), but you call execute():
# execute() checks the inputs, calls run(), then checks the outputs.
output = node.execute(text="hello kailash")
assert output == {"result": "HELLO KAILASH"}, "Direct execute() call works"

# ── 2. Registration ─────────────────────────────────────────────────
# The decorator already registered the class under its own name.

assert NodeRegistry.get("UpperCaseNode") is UpperCaseNode

# NodeRegistry.register() does the same job as a function call.
# Use alias to register the class under a second name.
NodeRegistry.register(UpperCaseNode, alias="ShoutNode")
assert NodeRegistry.get("ShoutNode") is UpperCaseNode

# ── 3. Use custom node in a workflow ────────────────────────────────
# A registered custom node is used exactly like a built-in node.

builder = WorkflowBuilder()

builder.add_node(
    "PythonCodeNode",
    "source",
    {
        "code": "output = 'the kailash sdk is powerful'",
        "output_type": "str",
    },
)
builder.add_node("UpperCaseNode", "upper", {})
builder.connect("source", "upper", mapping={"output": "text"})

workflow = builder.build(name="custom-node-demo")
assert len(workflow.nodes) == 2

# Execute
with LocalRuntime() as runtime:
    results, run_id = runtime.execute(workflow)

upper_result = results["upper"]["result"]
assert upper_result == "THE KAILASH SDK IS POWERFUL"
print(f"Custom node result: {upper_result}")

# ── 4. Edge case: Node without required input ───────────────────────
# "text" is declared with required=True. If it is missing, execute()
# raises NodeValidationError and run() is never called.

try:
    node.execute()  # No text provided
    assert False, "Should have raised NodeValidationError"
except NodeValidationError as e:
    assert "Required parameter 'text' not provided" in str(e)
    print("Missing input caught before run()")

# ── 5. Async node pattern ───────────────────────────────────────────
# For work that waits (network calls, databases), inherit from AsyncNode
# and implement async_run() instead of run().
# The runtime handles both sync and async nodes transparently.
# DIV-013: In Rust, ALL nodes are async (no sync variant).


@register_node()
class AsyncGreetNode(AsyncNode):
    """Greets by name."""

    def get_parameters(self) -> dict[str, NodeParameter]:
        return {"name": NodeParameter(name="name", type=str, required=True)}

    def get_output_schema(self) -> dict[str, NodeParameter]:
        return {"greeting": NodeParameter(name="greeting", type=str)}

    async def async_run(self, **kwargs: Any) -> dict[str, Any]:
        """The runtime awaits this for you."""
        await asyncio.sleep(0.01)  # stands in for a slow network call
        return {"greeting": f"Hello, {kwargs['name']}!"}


# Async nodes work in workflows just like sync nodes
async_builder = WorkflowBuilder()
async_builder.add_node("UpperCaseNode", "upper", {"text": "kailash"})
async_builder.add_node("AsyncGreetNode", "greet", {})
async_builder.connect("upper", "greet", mapping={"result": "name"})

with LocalRuntime() as runtime:
    async_results, _ = runtime.execute(async_builder.build(name="async-node-demo"))

assert async_results["greet"]["greeting"] == "Hello, KAILASH!"
print(f"Async node result: {async_results['greet']['greeting']}")

print("PASS: 00-core/03_custom_nodes")
