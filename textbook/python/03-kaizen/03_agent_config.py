# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
# ════════════════════════════════════════════════════════════════════════
# Kailash SDK Textbook — Kaizen / Agent Configuration
# ════════════════════════════════════════════════════════════════════════
# OBJECTIVE: Configure agents with KaizenConfig and AgentManager
# LEVEL: Intermediate
# PARITY: Full — Rust has AgentConfig with same progressive-disclosure
# VALIDATES: KaizenConfig, configure(), get_resolved_config(), Kaizen,
#            AgentManager, templates, load_config_from_env()
#
# Run: uv run python textbook/python/03-kaizen/03_agent_config.py
# ════════════════════════════════════════════════════════════════════════
"""

from __future__ import annotations

import os

from dotenv import load_dotenv

load_dotenv()

import kaizen
from kaizen import AgentManager, Framework, Kaizen, KaizenConfig

# "offline-demo" is only a label for when no model is configured.
# This tutorial creates agents but never calls a model.
model = os.environ.get("DEFAULT_LLM_MODEL", "offline-demo")

# ── 1. KaizenConfig — framework-wide settings ───────────────────────
# KaizenConfig is a dataclass that holds the settings of one Kaizen
# instance. Every field has a default, and most features start switched off.

config = KaizenConfig()
assert config.cache_enabled is True
assert config.transparency_enabled is False

# ── 2. Global defaults via kaizen.configure() ───────────────────────
# configure() stores global defaults. Use the KaizenConfig field names.
# get_resolved_config() returns the settings you have stored so far.

kaizen.configure(
    signature_programming_enabled=True,
    mcp_enabled=False,
    multi_agent_enabled=True,
    transparency_enabled=True,
)

resolved = kaizen.get_resolved_config()
assert resolved["multi_agent_enabled"] is True
assert resolved["transparency_enabled"] is True

# ── 3. Kaizen — the framework instance ──────────────────────────────
# Kaizen is the entry point of the framework. Framework is another name
# for the same class.
#
# Pass the resolved settings in yourself. Kaizen() on its own uses the
# KaizenConfig defaults and does not read what you gave to configure().

assert Kaizen is Framework, "Framework is an alias for Kaizen"

framework = Kaizen(config=resolved)
assert framework.config["transparency_enabled"] is True

plain = Kaizen()
assert plain.config["transparency_enabled"] is False, "Only the defaults"

# ── 4. AgentManager — create and track agents ───────────────────────
# An AgentManager belongs to one Kaizen instance, so it needs that
# instance as its argument. It creates agents and keeps them by ID.

manager = AgentManager(kaizen_instance=framework)
assert manager.kaizen is framework

reviewer = manager.create_agent("reviewer", {"model": model, "temperature": 0.2})
assert manager.get_agent("reviewer") is reviewer
assert manager.list_agents() == ["reviewer"]
assert manager.get_agent("unknown") is None, "Unknown IDs return None"

# IDs must be unique within one manager
try:
    manager.create_agent("reviewer", {"model": model})
    assert False, "A repeated agent ID should raise ValueError"
except ValueError as e:
    assert "already exists" in str(e)

# A template is a named set of settings that you can reuse.
# Settings passed to create_agent() win over the template.
manager.register_template("careful", {"model": model, "temperature": 0.0})
auditor = manager.create_agent("auditor", {"max_tokens": 500}, template="careful")
assert auditor.config["temperature"] == 0.0, "From the template"
assert auditor.config["max_tokens"] == 500, "From create_agent()"

assert manager.remove_agent("reviewer") is True
assert manager.remove_agent("reviewer") is False, "Already removed"
assert manager.list_agents() == ["auditor"]

# ── 5. The built-in manager ─────────────────────────────────────────
# Every Kaizen instance already has its own manager. In most programs you
# use framework.create_agent() and never build an AgentManager yourself.

framework.create_agent("helper", {"model": model})
assert isinstance(framework.agent_manager, AgentManager)
assert framework.agent_manager.list_agents() == ["helper"]

# ── 6. Load settings from environment variables ─────────────────────
# load_config_from_env() reads a fixed list of KAIZEN_* variables and
# converts each value to the right type.

os.environ["KAIZEN_CACHE_TTL"] = "60"
os.environ["KAIZEN_TRANSPARENCY_ENABLED"] = "false"

env_config = kaizen.load_config_from_env(prefix="KAIZEN_")
assert env_config["cache_ttl"] == 60, "Converted to an integer"
assert env_config["transparency_enabled"] is False, "Converted to a boolean"

# When two sources set the same field, configure() wins over the environment.
# The full order, weakest first: file, environment, configure(), then a
# dictionary passed to get_resolved_config().
resolved = kaizen.get_resolved_config()
assert resolved["cache_ttl"] == 60, "Only the environment sets this"
assert resolved["transparency_enabled"] is True, "configure() wins"
assert kaizen.get_resolved_config({"cache_ttl": 5})["cache_ttl"] == 5

# ── 7. Reset ────────────────────────────────────────────────────────
# clear_global_config() forgets every stored setting. Useful in tests.

kaizen.clear_global_config()
assert kaizen.get_resolved_config() == {}

print("PASS: 03-kaizen/03_agent_config")
