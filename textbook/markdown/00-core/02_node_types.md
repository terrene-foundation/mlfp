# Chapter 2: Built-in Node Types

## Overview

Kailash ships with a registry of built-in node types that cover common processing tasks -- from executing Python code to making API calls, transforming data, and managing control flow. This chapter teaches you how to discover available node types through the `NodeRegistry`, inspect their metadata and parameters, and use them in workflows. Understanding the node catalog is essential before you start building custom nodes.

## Prerequisites

- [Chapter 1: WorkflowBuilder Basics](01_workflow_builder.md) -- you should know how to create builders, add nodes, and build workflows
- Kailash SDK installed

## Concepts

### Concept 1: NodeRegistry

The `NodeRegistry` is a global dictionary that maps string names to `Node` classes. When you call `add_node("PythonCodeNode", ...)`, the builder looks up `"PythonCodeNode"` in the registry to find the corresponding class. Built-in nodes are registered automatically at import time via the `@register_node()` decorator.

- **What**: A singleton registry mapping node type names (strings) to Node classes
- **Why**: Decouples workflow definitions from concrete node implementations -- you can reference nodes by name in config files, databases, or user interfaces without importing the class directly
- **How**: The `@register_node()` decorator calls `NodeRegistry.register(node_class, alias)` when the module loads. `NodeRegistry.get(name)` retrieves the class, and `NodeRegistry.list_nodes()` returns a dict of every registered name and its class
- **When**: Use it to discover available nodes, verify a node type exists, or dynamically construct workflows

### Concept 2: NodeMetadata

Every node class carries metadata: a human-readable name, description, version, and a set of tags for categorization. This metadata is used by tooling (visual editors, documentation generators) and is accessible at runtime for introspection.

### Concept 3: NodeParameter

`NodeParameter` describes a single input or output of a node -- its name, type, whether it is required, a description, and an optional default value. The collection of input and output parameters defines the node's contract: what data it expects and what data it produces. The type is a real Python type such as `str` or `list`, because the SDK uses it to check values when the node runs.

### Concept 4: The Memory Limit

`PythonCodeNode` limits memory to 512 MB by default. On Linux the limit covers the whole Python program, and the data libraries the SDK loads already reserve more than that, so a small workflow can stop with a `MemoryError`. Raise the limit once with `set_security_config(SecurityConfig(memory_limit=...))` before you run a workflow.

### Key API

| Method / Class              | Parameters                                                                 | Returns         | Description                                                                          |
| --------------------------- | -------------------------------------------------------------------------- | --------------- | ------------------------------------------------------------------------------------ |
| `NodeRegistry.list_nodes()` | --                                                                         | `dict`          | All registered nodes: name to class                                                  |
| `NodeRegistry.get()`        | `node_name: str`                                                           | `Node` class    | Look up a node class by name. Raises `NodeConfigurationError` if the name is unknown |
| `NodeRegistry.register()`   | `node_class: type`, `alias: str = None`                                    | `None`          | Register a node class, under its own name or an alias                                |
| `NodeMetadata()`            | `name: str`, `description: str`, `version: str`, `tags: set`               | `NodeMetadata`  | Node metadata descriptor                                                             |
| `NodeParameter()`           | `name: str`, `type: type`, `description: str`, `required: bool`, `default` | `NodeParameter` | Input/output parameter descriptor                                                    |
| `set_security_config()`     | `config: SecurityConfig`                                                   | `None`          | Set limits, such as `memory_limit`, for code nodes                                   |

## Code Walkthrough

```python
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
```

### Step-by-Step Explanation

1. **Memory limit**: `set_security_config()` raises the memory limit before any workflow runs.

2. **NodeRegistry.list_nodes()**: Returns a dict of every node type registered so far. The number depends on which modules have been imported, because Kailash loads node modules only when they are needed.

3. **NodeRegistry.get()**: Returns the class for a node type name. The class is always a subclass of `Node`. An unknown name raises `NodeConfigurationError`, and the message lists the names you can use.

4. **NodeMetadata**: Describes a node for people and tools. The `tags` field defaults to an empty set and is useful for grouping nodes (for example `"transform"`, `"ai"`, `"data"`).

5. **NodeParameter**: Defines a single port on a node. `required=True` means the workflow must provide this input, through a connection, the node's config or a parameter override. `default` is the value used when an optional input is not given.

6. **Workflow execution**: The two-node workflow generates the list `[1, 2, 3, 4, 5]` and passes it to a node that sums it. The answer, 15, is in `results["sum_it"]["output"]`. The `with` block closes the runtime for you.

## Common Mistakes

| Mistake                                  | Correct Pattern                           | Why                                                                              |
| ---------------------------------------- | ----------------------------------------- | -------------------------------------------------------------------------------- |
| Looking up a misspelled node name        | `NodeRegistry.get("PythonCodeNode")`      | `get()` raises `NodeConfigurationError` for unknown names                        |
| Writing the type in quotes: `type="str"` | `type=str`                                | The SDK checks values against the type, so it must be a real Python type         |
| Ignoring `required=True` parameters      | Connect or configure every required input | The workflow stops with `WorkflowValidationError`, which names the missing input |
| Assuming all nodes are loaded            | Import the relevant module first          | Nodes are registered when their module is imported                               |

## Exercises

1. Call `NodeRegistry.list_nodes()` and count how many node types are available. Try importing `kailash.nodes` submodules and check if the count increases.
2. Create a `NodeParameter` with `required=False` and no `default`. What value does the node receive when no input is connected?
3. Build a workflow that uses `PythonCodeNode` to generate a dictionary and another node to extract a specific key from it.

## Key Takeaways

- `NodeRegistry` is the global catalog of all available node types
- Built-in nodes are registered automatically via `@register_node()` at import time
- `NodeMetadata` describes a node (name, description, version, tags) for introspection
- `NodeParameter` defines the input/output contract: name, type, required flag, and default
- `PythonCodeNode` is the most versatile built-in node -- it executes arbitrary Python code strings
- Results from `runtime.execute()` are returned as a `(dict, run_id)` tuple

## Next Chapter

[Chapter 3: Custom Nodes](03_custom_nodes.md) -- Learn how to create your own node types by subclassing `Node` and registering them with the `NodeRegistry`.
