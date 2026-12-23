# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
# ════════════════════════════════════════════════════════════════════════
# Kailash SDK Textbook — Core / Built-in Node Types
# ════════════════════════════════════════════════════════════════════════
# OBJECTIVE: Discover and use the built-in node types from NodeRegistry
# LEVEL: Basic
# PARITY: Equivalent — Python has ~18 specialized node types via
#         @register_node; Rust uses Agent struct with AgentConfig (DIV-011)
# VALIDATES: NodeRegistry.list_nodes(), NodeRegistry.get(), NodeMetadata,
#            NodeParameter, built-in nodes
#
# Run: uv run python textbook/python/00-core/02_node_types.py
# ════════════════════════════════════════════════════════════════════════
"""

from __future__ import annotations

from kailash import LocalRuntime, Node, NodeMetadata, NodeParameter, WorkflowBuilder
from kailash.nodes import NodeRegistry
from kailash.sdk_exceptions import NodeConfigurationError
from kailash.security import SecurityConfig, set_security_config

# ── Setup: memory limit ─────────────────────────────────────────────
# PythonCodeNode limits memory to 512 MB by default. On Linux the limit
# covers the whole Python program, and the data libraries the SDK loads
# already reserve more than that. Without a higher limit, a small workflow
# can stop with a MemoryError. Set it once, before you run a workflow.

set_security_config(SecurityConfig(memory_limit=64 * 1024**3))  # 64 GB

# ── 1. NodeRegistry: discover available nodes ───────────────────────
# The registry is populated by @register_node decorators at import time.
# It maps string names → Node classes. list_nodes() returns a copy of that map.

registered_nodes = NodeRegistry.list_nodes()
assert isinstance(registered_nodes, dict), "list_nodes() returns name → class"
assert "PythonCodeNode" in registered_nodes
print(f"Registered node types: {len(registered_nodes)}")

# PythonCodeNode is always available (built-in)
python_code_cls = NodeRegistry.get("PythonCodeNode")
assert python_code_cls is registered_nodes["PythonCodeNode"]
assert issubclass(python_code_cls, Node), "Registered class extends Node"

# An unknown name raises an error that lists the names you can use
try:
    NodeRegistry.get("PythonCodNode")  # misspelled
    assert False, "Should have raised NodeConfigurationError"
except NodeConfigurationError as e:
    assert "not found in registry" in str(e)

# ── 2. NodeMetadata: inspect node information ───────────────────────
# Every Node class has metadata (name, description, version, tags).

metadata = NodeMetadata(name="ExampleNode", description="A test node", version="1.0.0")
assert metadata.name == "ExampleNode"
assert metadata.version == "1.0.0"
assert isinstance(metadata.tags, set), "Tags default to empty set"

# ── 3. NodeParameter: define inputs and outputs ─────────────────────
# Parameters describe what data flows into and out of a node.
# "type" is a real Python type (str, int, list...), not the word in quotes.
# The SDK uses it to check values when the node runs.

param = NodeParameter(
    name="input_data",
    type=str,
    description="The input string to process",
    required=True,
)
assert param.name == "input_data"
assert param.type is str
assert param.required is True

optional_param = NodeParameter(
    name="separator",
    type=str,
    description="Optional separator",
    required=False,
    default=",",
)
assert optional_param.required is False
assert optional_param.default == ","

# ── 4. Using PythonCodeNode in a workflow ───────────────────────────
# PythonCodeNode executes Python code strings in a sandboxed environment.
# Config keys: "code" (str), "inputs" (dict), "output_type" (str)

builder = WorkflowBuilder()

# A node that generates a list
builder.add_node(
    "PythonCodeNode",
    "make_list",
    {
        "code": "output = [1, 2, 3, 4, 5]",
        "output_type": "list",
    },
)

# A node that sums the list
builder.add_node(
    "PythonCodeNode",
    "sum_it",
    {
        "code": "output = sum(numbers)",
        "inputs": {"numbers": "list"},
        "output_type": "int",
    },
)

builder.connect("make_list", "sum_it", mapping={"output": "numbers"})

workflow = builder.build(name="node-types-demo")
assert len(workflow.nodes) == 2

# Execute and verify
with LocalRuntime() as runtime:
    results, run_id = runtime.execute(workflow)

assert run_id is not None, "execute() returns a run_id"
assert isinstance(results, dict), "Results are a dict keyed by node_id"

# Results are nested: {node_id: {output_name: value}}
# The code set a variable called "output", so that is the output name.
sum_result = results["sum_it"]["output"]
assert sum_result == 15, "1 + 2 + 3 + 4 + 5"
print(f"Sum result: {sum_result}")

print("PASS: 00-core/02_node_types")
