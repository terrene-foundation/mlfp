# Chapter 1: WorkflowBuilder Basics

## Overview

Every Kailash application begins with a **workflow** -- a directed graph of processing nodes wired together to form a data pipeline. The `WorkflowBuilder` is your entry point: it provides a fluent API for adding nodes, connecting them, and turning the graph into a `Workflow` object ready for execution. This chapter teaches you how to create, wire, validate, and inspect workflows from scratch.

## Prerequisites

- Python 3.11+ installed
- Kailash SDK installed (`pip install kailash`)
- No prior Kailash knowledge required -- this is where you start

## Concepts

### Concept 1: The Builder Pattern

WorkflowBuilder uses the **builder pattern** -- you accumulate configuration (nodes, connections) through method calls, then finalize everything with a single `.build()` call. This keeps the two steps apart: `add_node()` and `connect()` catch simple mistakes straight away, such as a repeated node ID, and `build()` then creates every node and checks the whole graph. Add both nodes before you connect them.

- **What**: A container that collects nodes and connections before producing a workflow
- **Why**: You can put a workflow together step by step and check the whole graph once, at the end
- **How**: The builder keeps `nodes` (a dict, by node ID) and `connections` (a list). `build()` uses them to create a new `Workflow` object
- **When**: Use WorkflowBuilder whenever you need a multi-step processing pipeline. For simple single-record CRUD, use DataFlow Express instead

### Concept 2: Nodes

Nodes are the processing units in a workflow. Each node has a **type** (what it does), a **node ID** (a unique string identifier), and a **configuration dictionary** (parameters that control its behavior). The simplest built-in node type is `PythonCodeNode`, which executes a Python code string.

### Concept 3: Connections

Connections define how data flows between nodes. A connection maps an **output port** of one node to an **input port** of another. The default port name is `"data"`, but you can use explicit port names via the `mapping` parameter or the `from_output`/`to_input` keyword arguments.

### Concept 4: The Workflow Object

`build()` returns a `Workflow`. It holds the checked graph plus optional metadata (name, description, version). Look inside it with `workflow.nodes`, `workflow.connections` and `workflow.get_node(node_id)`. Each call to `build()` creates a new, separate `Workflow`, so you can run one workflow many times and still change the builder for the next one.

### Key API

| Method                 | Parameters                                                                                                  | Returns             | Description                                  |
| ---------------------- | ----------------------------------------------------------------------------------------------------------- | ------------------- | -------------------------------------------- |
| `WorkflowBuilder()`    | --                                                                                                          | `WorkflowBuilder`   | Create an empty builder                      |
| `add_node()`           | `node_type: str`, `node_id: str`, `config: dict`                                                            | `str` (the node_id) | Add a node to the builder                    |
| `connect()`            | `from_node: str`, `to_node: str`, `mapping: dict = None`, `from_output: str = None`, `to_input: str = None` | `None`              | Wire an output port to an input port         |
| `build()`              | `workflow_id: str = None`, plus optional `name`, `description`, `version`, `author`                         | `Workflow`          | Create the nodes and check the graph         |
| `builder.nodes`        | --                                                                                                          | `dict`              | Added nodes, by node ID                      |
| `builder.connections`  | --                                                                                                          | `list`              | Added connections                            |
| `workflow.nodes`       | --                                                                                                          | `dict`              | Node descriptions, by node ID                |
| `workflow.connections` | --                                                                                                          | `list`              | Connections in the workflow                  |
| `workflow.get_node()`  | `node_id: str`                                                                                              | `Node` or `None`    | The node object, or `None` for an unknown ID |

## Code Walkthrough

```python
from __future__ import annotations

from kailash import Workflow, WorkflowBuilder

# ── 1. Create an empty builder ──────────────────────────────────────

builder = WorkflowBuilder()

# The builder starts with no nodes and no connections
assert len(builder.nodes) == 0, "Builder should start empty"
assert len(builder.connections) == 0, "No connections yet"

# ── 2. Add nodes ────────────────────────────────────────────────────
# Preferred pattern: add_node("NodeType", "node_id", {config_dict})
# Returns the node_id for chaining convenience.

node_id_1 = builder.add_node(
    "PythonCodeNode",
    "generate",
    {
        "code": "output = 'Hello from Kailash!'",
        "output_type": "str",
    },
)

node_id_2 = builder.add_node(
    "PythonCodeNode",
    "transform",
    {
        "code": "output = text.upper()",
        "inputs": {"text": "str"},
        "output_type": "str",
    },
)

assert node_id_1 == "generate", "add_node returns the node_id"
assert node_id_2 == "transform"
assert len(builder.nodes) == 2, "Two nodes added"

# ── 3. Connect nodes ────────────────────────────────────────────────
# connect() supports three patterns:
#   connect("src", "dst")                    → default "data" → "data"
#   connect("src", "dst", mapping={"a": "b"})→ explicit port mapping
#   connect("src", "dst", from_output="a", to_input="b") → named ports

builder.connect("generate", "transform", mapping={"output": "text"})

assert len(builder.connections) == 1, "One connection added"

# ── 4. Build the workflow ───────────────────────────────────────────
# build() creates each node, checks the graph and returns a Workflow object.
# Optional: pass workflow_id, name, description, version.

workflow = builder.build(
    name="hello-workflow",
    description="A minimal two-node workflow",
    version="1.0.0",
)

assert isinstance(workflow, Workflow), "build() returns a Workflow"
assert workflow.name == "hello-workflow"
assert workflow.version == "1.0.0"

# ── 5. Inspect the workflow ─────────────────────────────────────────
# workflow.nodes is a dict: node ID -> description of the node.
# workflow.connections is a list of the links between nodes.
# workflow.get_node(id) returns the node object that will do the work.

assert len(workflow.nodes) == 2
assert "generate" in workflow.nodes
assert "transform" in workflow.nodes
assert workflow.nodes["generate"].node_type == "PythonCodeNode"
assert workflow.get_node("generate") is not None
assert workflow.get_node("missing") is None, "Unknown ID returns None"
assert len(workflow.connections) == 1

# ── 6. Edge case: duplicate node IDs ───────────────────────────────
# Adding a node with an existing ID raises WorkflowValidationError.

from kailash.sdk_exceptions import WorkflowValidationError

try:
    builder.add_node("PythonCodeNode", "generate", {"code": "x = 1"})
    assert False, "Should have raised WorkflowValidationError"
except WorkflowValidationError:
    pass  # Expected: duplicate node ID

# ── 7. Edge case: connect non-existent node ────────────────────────

try:
    builder.connect("nonexistent", "transform")
    assert False, "Should have raised WorkflowValidationError"
except WorkflowValidationError:
    pass  # Expected: source node not found

# ── 8. Edge case: build with no nodes ──────────────────────────────

empty_builder = WorkflowBuilder()
empty_wf = empty_builder.build(name="empty")
assert len(empty_wf.nodes) == 0, "Empty workflow is valid"

print("PASS: 00-core/01_workflow_builder")
```

### Step-by-Step Explanation

1. **Import**: `WorkflowBuilder` and `Workflow` both come from `kailash`. A `Workflow` is what `build()` returns.

2. **Empty builder**: A fresh `WorkflowBuilder()` has zero nodes and zero connections.

3. **Adding nodes**: `add_node("PythonCodeNode", "generate", {...})` adds a node of type `PythonCodeNode` with the ID `"generate"`. The config dict sets the code to run and declares the output type. The method returns the node ID.

4. **Connecting nodes**: `connect("generate", "transform", mapping={"output": "text"})` sends the `"output"` port of `"generate"` to the `"text"` input of `"transform"`.

5. **Building**: `build()` creates every node, checks the graph, and returns a `Workflow`. You can attach metadata such as `name`, `description` and `version`.

6. **Inspection**: `workflow.nodes` is a dict of node descriptions, `workflow.connections` is a list of links, and `workflow.get_node("generate")` returns the node object itself.

7. **Duplicate IDs**: Adding a second node with the same ID raises `WorkflowValidationError` in `add_node()`, before you call `build()`.

8. **Non-existent connections**: Connecting to a node that does not exist raises `WorkflowValidationError` in `connect()`.

9. **Empty workflows**: An empty workflow is valid. `build()` succeeds and returns a workflow with zero nodes.

## Common Mistakes

| Mistake                                                           | Correct Pattern                                 | Why                                                                                               |
| ----------------------------------------------------------------- | ----------------------------------------------- | ------------------------------------------------------------------------------------------------- |
| `runtime.execute(builder)`                                        | `runtime.execute(builder.build())`              | The runtime needs a `Workflow`. Passing the builder raises an error.                              |
| Using variable names for node IDs                                 | `add_node("PythonCodeNode", "my_node", {...})`  | Fixed IDs make results, logs and saved workflows easy to match up. Use string literals.           |
| Forgetting `mapping` when ports do not match                      | `connect("a", "b", mapping={"output": "text"})` | Without `mapping`, `"data"` is connected to `"data"`, which may not match your node's port names. |
| Changing the builder and expecting an existing workflow to change | Call `build()` again                            | Each `Workflow` is a separate object. Later changes to the builder do not reach it.               |

## Exercises

1. Create a three-node workflow: one that generates a list of numbers, one that filters for even numbers, and one that sums them. Use `PythonCodeNode` for all three.
2. What happens if you call `build()` twice on the same builder? Does it return the same `Workflow` instance or a new one?
3. Try connecting two nodes with `connect("a", "b")` (no mapping) when the source node's output is named `"output"` instead of `"data"`. Run the workflow and look at the results for the second node. What do you see? Add these lines after your `connect()` call to run the workflow. Chapter 2 explains the runtime and the memory limit.

   ```python
   from kailash import LocalRuntime
   from kailash.security import SecurityConfig, set_security_config

   set_security_config(SecurityConfig(memory_limit=64 * 1024**3))

   with LocalRuntime() as runtime:
       results, run_id = runtime.execute(builder.build())
   print(results["b"])
   ```

## Key Takeaways

- `WorkflowBuilder` is the entry point for all workflow construction in Kailash
- You add nodes and connections first; `build()` then checks the whole graph
- `add_node()` takes a type string, a node ID string, and a config dict
- `connect()` wires output ports to input ports, with `mapping` for explicit routing
- The resulting `Workflow` can be executed repeatedly
- Duplicate node IDs and references to non-existent nodes are caught immediately

## Next Chapter

[Chapter 2: Node Types](02_node_types.md) -- Discover the built-in node types available through the `NodeRegistry`, and learn how to inspect node metadata and parameters.
