# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
# ════════════════════════════════════════════════════════════════════════
# Kailash SDK Textbook — Kaizen / LLM Providers
# ════════════════════════════════════════════════════════════════════════
# OBJECTIVE: Configure LLM providers via environment variables
# LEVEL: Intermediate
# PARITY: Full — Rust has llm module with multi-provider support
# VALIDATES: get_adapter_for_model(), get_adapter(), API key handling,
#            cost estimation
#
# No API key is needed. Creating an adapter does not contact the provider.
#
# Run: uv run python textbook/python/03-kaizen/04_llm_providers.py
# ════════════════════════════════════════════════════════════════════════
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from kaizen_agents.delegate.adapters import get_adapter, get_adapter_for_model

# ── 1. Model configuration via environment ──────────────────────────
# Put model names and keys in the .env file, not in the code:
#   DEFAULT_LLM_MODEL — the model your agents use
#   ANTHROPIC_API_KEY, OPENAI_API_KEY, GOOGLE_API_KEY — provider keys
#
# "offline-demo" is only a label for when no model is configured.

model = os.environ.get("DEFAULT_LLM_MODEL", "offline-demo")
assert len(model) > 0, "Model name must be non-empty"

# ── 2. Provider detection from model name ───────────────────────────
# get_adapter_for_model() picks the provider from the start of the name:
#   claude-*       → Anthropic
#   gemini-*       → Google
#   anything else  → OpenAI
#
# The model names below are made up. We pass a placeholder as the key, so
# the adapter can be created. Nothing is sent to the provider.


def provider_class(model_name: str) -> str:
    """Name of the adapter class chosen for a model name."""
    adapter = get_adapter_for_model(model_name, api_key="placeholder")
    return type(adapter).__name__


assert provider_class("claude-example") == "AnthropicStreamAdapter"
assert provider_class("gemini-example") == "GoogleStreamAdapter"
assert provider_class("gpt-example") == "OpenAIStreamAdapter"
assert provider_class("my-own-model") == "OpenAIStreamAdapter", "The fallback"

# ── 3. Choosing the provider yourself ───────────────────────────────
# Some names do not show the provider. Then name the provider directly.
# Ollama runs models on your own computer, so it needs no key.

local = get_adapter("ollama", model="my-own-model")
assert type(local).__name__ == "OllamaStreamAdapter"

try:
    get_adapter("no-such-provider")
    assert False, "Unknown provider should raise ValueError"
except ValueError as e:
    assert "Supported providers: openai, anthropic, google, ollama" in str(e)

# ── 4. Missing keys fail early ──────────────────────────────────────
# If you do not pass api_key, the adapter reads it from the environment.
# If there is no key, you get a clear error when you create the adapter,
# not later in the middle of a request.

saved_key = os.environ.pop("ANTHROPIC_API_KEY", None)  # Hide it for this check
try:
    get_adapter_for_model("claude-example")
    assert False, "A missing key should raise ValueError"
except ValueError as e:
    assert "ANTHROPIC_API_KEY" in str(e)
finally:
    if saved_key is not None:
        os.environ["ANTHROPIC_API_KEY"] = saved_key

# To use an adapter, give it to a Delegate:
#
#   delegate = Delegate(model=model, adapter=get_adapter_for_model(model))

# ── 5. Cost estimation by provider ──────────────────────────────────
# With a budget, Delegate estimates cost from a built-in table of US
# dollars per 1 million tokens. The first matching prefix is used:

cost_table = {
    "claude-": {"input": 3.0, "output": 15.0},
    "gpt-4o": {"input": 2.5, "output": 10.0},
    "gpt-4": {"input": 30.0, "output": 60.0},
    "gpt-5": {"input": 10.0, "output": 30.0},
    "o1": {"input": 15.0, "output": 60.0},
    "o3": {"input": 12.0, "output": 48.0},
    "o4": {"input": 12.0, "output": 48.0},
    "gemini-": {"input": 1.25, "output": 5.0},
}

# Check our copy against the SDK's own table, so it cannot go out of date.
from kaizen_agents.delegate import delegate as delegate_module

assert {k: v["input"] for k, v in cost_table.items()} == (
    delegate_module._COST_PER_1M_INPUT
)
assert {k: v["output"] for k, v in cost_table.items()} == (
    delegate_module._COST_PER_1M_OUTPUT
)

# A name that matches no prefix is estimated at $3 input, $15 output.
# These are rough figures for budgets. Real prices change; check your bill.

# ── 6. Security: keys only in the environment ───────────────────────
# The standard pattern:
#
#   from dotenv import load_dotenv
#   load_dotenv()                             # Reads the .env file
#   adapter = get_adapter_for_model(model)    # Finds the key by itself
#
# List .env in .gitignore, so that your keys are never committed.
# As a simple check, make sure no real key from the environment is in this file:

source = Path(__file__).read_text(encoding="utf-8")
for key_name in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GOOGLE_API_KEY"):
    key = os.environ.get(key_name)
    if key and len(key) >= 20:  # Shorter values are not real keys
        assert key not in source, f"{key_name} is written in the code"

print("PASS: 03-kaizen/04_llm_providers")
