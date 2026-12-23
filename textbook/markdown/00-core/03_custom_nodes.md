# Chapter 3: Custom Nodes

## Overview

While built-in nodes cover many common tasks, real-world workflows often need domain-specific processing logic. This chapter teaches you how to create custom nodes by subclassing `Node`, describing the inputs and outputs, implementing the `run()` method, and registering your node with the `NodeRegistry` so it can be referenced by name in workflows. You will also learn the async node pattern.

## Prerequisites

- [Chapter 1: WorkflowBuilder Basics](01_workflow_builder.md)
- [Chapter 2: Node Types](02_node_types.md) -- understanding of `NodeMetadata`, `NodeParameter`, and `NodeRegistry`

## Concepts

### Concept 1: Node Subclassing

Every custom node inherits from the `Node` base class. You write these methods:

1. **`get_parameters()`** (required) -- returns a dict of input names to `NodeParameter` instances
2. **`run()`** (required) -- receives the inputs as keyword arguments and returns a dict of outputs
3. **`get_output_schema()`** (optional) -- returns a dict of output names to `NodeParameter` instances

The SDK fills in `node.metadata` for you: the class name becomes the name, and the docstring becomes the description.

- **What**: A Python class that extends `Node` with your own processing logic
- **Why**: Custom nodes turn your logic into reusable, testable units that can be wired into any workflow
- **How**: You write `run()`, but you and the runtime call `execute()`. It checks the inputs against `get_parameters()`, calls `run()`, then checks the outputs against `get_output_schema()`
- **When**: When no built-in node handles your specific transformation or computation

### Concept 2: Node Registration

Put `@register_node()` above your class to add it to the `NodeRegistry` under its class name. The brackets are needed. `NodeRegistry.register(NodeClass)` does the same job as a function call, and `alias="OtherName"` registers the class under another name. Once registered, your node is used exactly like a built-in node.

### Concept 3: Async Nodes

Some work spends most of its time waiting: calling an API, reading files, querying a database. For this, inherit from `AsyncNode` and implement `async_run()` instead of `run()`. The runtime awaits it for you, so sync and async nodes can be mixed in one workflow.

### Key API

| Method / Class                                  | Description                                                   |
| ----------------------------------------------- | ------------------------------------------------------------- |
| `Node` (base class)                             | Import from `kailash`                                         |
| `AsyncNode` (base class)                        | Import from `kailash.nodes.base_async`                        |
| `get_parameters()`                              | You write this. Returns a dict of `NodeParameter`: the inputs |
| `get_output_schema()`                           | Optional. Returns a dict of `NodeParameter`: the outputs      |
| `run(**kwargs)`                                 | You write this for a `Node`. Returns `dict[str, Any]`         |
| `async_run(**kwargs)`                           | You write this for an `AsyncNode`. Returns `dict[str, Any]`   |
| `execute(**inputs)`                             | You call this. Checks inputs, runs the node, checks outputs   |
| `node.metadata`                                 | `NodeMetadata` with the node's name and description           |
| `@register_node(alias=None)`                    | Register a class. Import from `kailash.nodes.base`            |
| `NodeRegistry.register(node_class, alias=None)` | Register a class with a function call                         |
| `NodeRegistry.get(node_name)`                   | Look up a registered class by name                            |

## Code Walkthrough

```python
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
```

### Step-by-Step Explanation

1. **Memory limit**: `set_security_config()` raises the memory limit for `PythonCodeNode`, as explained in Chapter 2.

2. **Subclassing**: `UpperCaseNode(Node)` declares its inputs in `get_parameters()`, its outputs in `get_output_schema()`, and does the work in `run()`.

3. **Direct testing**: Create the node and call `node.execute(text="hello kailash")`. You do not need a workflow or a runtime to test a node.

4. **Registration**: `@register_node()` makes the node available by name. `NodeRegistry.register(UpperCaseNode, alias="ShoutNode")` adds a second name for the same class.

5. **In a workflow**: `add_node("UpperCaseNode", "upper", {})` works just like it does for built-in nodes. The connection sends the first node's `output` to the `text` input.

6. **Missing input**: Because `text` is required, `execute()` raises `NodeValidationError` before `run()` starts. Inside `run()` you can rely on `kwargs["text"]` being there.

7. **Async nodes**: `AsyncGreetNode` inherits from `AsyncNode` and implements `async_run()`. The workflow runs a sync node and then an async node, and you call the runtime in the same way as before.

## Common Mistakes

| Mistake                                    | Correct Pattern                              | Why                                                                                     |
| ------------------------------------------ | -------------------------------------------- | --------------------------------------------------------------------------------------- |
| Forgetting to return a dict from `run()`   | `return {"result": value}`                   | Outputs must be a dict, with one key per output name                                    |
| Leaving out `get_parameters()`             | Always implement it, even if it returns `{}` | Python cannot create the node without it: `TypeError: Can't instantiate abstract class` |
| Writing `@register_node` without brackets  | `@register_node()`                           | `register_node()` is a call that returns the decorator                                  |
| Calling `run()` yourself                   | `node.execute(text="...")`                   | `run()` alone skips the input and output checks                                         |
| Using `self.text` instead of `kwargs`      | `text = kwargs["text"]`                      | Inputs are passed as keyword arguments, not set as attributes                           |
| Writing `run()` on an `AsyncNode`          | Implement `async_run()`                      | `AsyncNode` always runs `async_run()`                                                   |
| Using a name another module has registered | Pass a different `alias`                     | Registering the name again from another file raises `NodeConfigurationError`            |

## Exercises

1. Create a `ReverseStringNode` that reverses input text. Register it and use it in a workflow.
2. Create an async node that simulates a network delay using `asyncio.sleep(0.1)` before returning a result. Wire it into a workflow and execute it.
3. What happens if `run()` leaves out an output that `get_output_schema()` declares? What happens if it returns an extra one?

## Key Takeaways

- Custom nodes extend `Node` and implement `get_parameters()` and `run()`; `get_output_schema()` is optional
- `run()` receives inputs as keyword arguments and must return a dict of outputs
- Call `execute()`, not `run()`, so that inputs and outputs are checked
- `@register_node()` makes custom nodes available by string name in workflows
- Async nodes extend `AsyncNode` and implement `async_run()` -- the runtime handles both kinds
- Custom nodes can be tested directly without a workflow or runtime

## Next Chapter

[Chapter 4: Connections and Wiring](../../python/00-core/04_connections.py) -- Deep dive into the connection system: default ports, explicit mappings, fan-out patterns, and edge cases.
