# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
# ════════════════════════════════════════════════════════════════════════
# Kailash SDK Textbook — Nexus / Hello Nexus
# ════════════════════════════════════════════════════════════════════════
# OBJECTIVE: Create a Nexus instance, register a workflow, and inspect
#            the registration without starting the server
# LEVEL: Basic
# PARITY: Full — Rust has Nexus::new() with same constructor pattern
# VALIDATES: Nexus(), register(), @handler, list_workflows(),
#            list_handlers(), PRESETS
#
# Run: uv run python textbook/python/02-nexus/01_hello_nexus.py
# ════════════════════════════════════════════════════════════════════════
"""

from __future__ import annotations

from kailash import WorkflowBuilder
from nexus import Nexus

# ── 1. Create a Nexus instance ──────────────────────────────────────
# Nexus is the multi-channel deployment platform. Like FastAPI, it
# provides a single instance that exposes workflows via API, CLI, and MCP.
# Default: port 8000 (API), port 3001 (MCP).

app = Nexus(
    api_port=8000,
    cors_origins=["http://localhost:3000"],  # Allow local frontend
    enable_durability=False,  # Disable caching for tutorial
)

assert isinstance(app, Nexus)

# ── 2. Register a workflow ──────────────────────────────────────────
# register(name, workflow) makes the workflow available on all channels:
#   - POST /workflows/{name}/execute (HTTP API)
#   - CLI: python -m nexus.cli run {name} --param key=value
#   - MCP tool: {name}
# In this version, a handler with named arguments, such as greet(name),
# works over HTTP but not when an agent calls it over MCP. Tutorial 03
# shows the form that works for MCP.

builder = WorkflowBuilder()
builder.add_node(
    "PythonCodeNode",
    "greet",
    {
        "code": "output = f'Hello, {name}!'",
        "inputs": {"name": "str"},
        "output_type": "str",
    },
)
workflow = builder.build(name="greeter")

app.register("greet", workflow)

# ── 3. Register via @handler decorator ──────────────────────────────
# @handler is the preferred pattern — it inspects the function signature
# to derive workflow parameters automatically.


@app.handler("add", description="Add two numbers")
async def add(a: int, b: int = 0) -> dict:
    return {"sum": a + b}


# ── 4. Inspect registered handlers ─────────────────────────────────
# The registry tracks everything you registered. A handler is wrapped in a
# workflow, so list_workflows() shows both names. list_handlers() shows
# only the functions registered with @handler.

registry = app._registry

assert set(registry.list_workflows()) == {"greet", "add"}
assert [h.name for h in registry.list_handlers()] == ["add"]

add_def = registry.get_handler("add")
assert [p.name for p in add_def.params] == ["a", "b"]
assert add_def.params[0].required is True  # a has no default
assert add_def.params[1].required is False  # b defaults to 0

print(f"Registered workflows: {sorted(registry.list_workflows())}")

# ── 5. Preset system ───────────────────────────────────────────────
# Nexus supports presets for one-line middleware configuration:
#   "none"        — no middleware
#   "lightweight" — CORS and security headers
#   "standard"    — adds CSRF protection and rate limiting
#   "saas" and "enterprise" — see 06_presets.py before you use these

from nexus import get_preset, PRESETS

assert set(PRESETS) == {"none", "lightweight", "standard", "saas", "enterprise"}
assert get_preset("lightweight") is PRESETS["lightweight"]

# ── 6. Nexus with preset ───────────────────────────────────────────

app_prod = Nexus(
    preset="lightweight",
    cors_origins=["https://app.example.com"],
    enable_durability=False,
)

assert isinstance(app_prod, Nexus)

# ── 7. Key Nexus concepts ──────────────────────────────────────────
# - register(): workflow → all channels (auto)
# - @handler: function → workflow → all channels (auto)
# - preset: one-line middleware stack
# - start(): begins listening (NOT called in this tutorial)
#
# NOTE: We don't call app.start() because it blocks — that's for
# production. Tutorials validate registration and configuration only.
#
# SECURITY: app.start() opens the HTTP and MCP ports to every machine that can
# reach yours, without a login check. Before you use it in production, add the
# login check and block the MCP port, as 06_presets.py shows in section 8.

print("PASS: 02-nexus/01_hello_nexus")
