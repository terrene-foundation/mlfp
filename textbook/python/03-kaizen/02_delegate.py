# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
# ════════════════════════════════════════════════════════════════════════
# Kailash SDK Textbook — Kaizen / Delegate
# ════════════════════════════════════════════════════════════════════════
# OBJECTIVE: Use Delegate — the primary entry point for autonomous AI execution
# LEVEL: Basic
# PARITY: Equivalent — Rust has DelegateEngine with similar progressive-disclosure
# VALIDATES: Delegate(), adapters, run(), run_sync(), budget tracking,
#            event types
#
# No API key is needed. With a key and DEFAULT_LLM_MODEL set, section 10
# also makes one short live call.
#
# Run: uv run python textbook/python/03-kaizen/02_delegate.py
# ════════════════════════════════════════════════════════════════════════
"""

from __future__ import annotations

import asyncio
import os

from dotenv import load_dotenv

load_dotenv()

from kaizen_agents import Delegate
from kaizen_agents.delegate import (
    BudgetExhausted,
    DelegateEvent,
    ErrorEvent,
    TextDelta,
    TurnComplete,
)
from kaizen_agents.delegate.adapters import (
    StreamEvent,
    StreamingChatAdapter,
    get_adapter_for_model,
)

# ── 1. Adapters — how a Delegate talks to a model ───────────────────
# A Delegate sends every request through an adapter. There is one adapter
# per provider, and creating a provider adapter needs that provider's API key.
#
# An adapter is any object with a stream_chat() method that yields
# StreamEvent objects. So we can write a small one that replays a fixed
# reply. It uses no network, no key and no money. The Delegate code around
# it is exactly the code you would use with a real model.


class ScriptedAdapter:
    """Replays one fixed reply. It stands in for a real model."""

    def __init__(self, words: list[str]) -> None:
        self.words = words

    async def stream_chat(self, messages, tools=None, **options):
        text = ""
        for word in self.words:
            text += word
            yield StreamEvent(event_type="text_delta", content=text, delta_text=word)
        usage = {"prompt_tokens": 1000, "completion_tokens": 500, "total_tokens": 1500}
        yield StreamEvent(event_type="done", content=text, usage=usage)


scripted = ScriptedAdapter(["Kailash ", "runs ", "workflows."])
assert isinstance(scripted, StreamingChatAdapter), "It has the right shape"

# ── 2. Layer 1: a minimal Delegate ──────────────────────────────────
# Model names come from the environment, never from the code.
# "offline-demo" is only a label for when no model is configured.

model = os.environ.get("DEFAULT_LLM_MODEL", "offline-demo")

delegate = Delegate(model=model, adapter=scripted)

assert delegate.model == model
assert delegate.budget_usd is None, "No budget cap by default"

# ── 3. Layer 2: a configured Delegate ───────────────────────────────
# Add tools, a system prompt, and a limit on turns.

configured = Delegate(
    model=model,
    adapter=scripted,
    tools=[],  # To add tools, pass a ToolRegistry (see 04-agents/01_delegate.py)
    system_prompt="You are a helpful code reviewer.",
    max_turns=20,
)

assert configured._config.max_turns == 20
assert configured.tool_registry.tool_names == []

# ── 4. Layer 3: a governed Delegate (budget tracking) ───────────────
# Use a new Delegate for each task. When you reuse one, every run adds the
# tokens of all earlier runs again. The estimate becomes too high, and the
# Delegate may refuse a run too early. But a new Delegate starts at zero, so
# its budget does not know what earlier tasks cost. Keep your own total.
#
# budget_usd turns on cost tracking. See 05_cost_tracking.py for details.
# It is not a hard limit: the cost is added up after a run ends, so one run
# can spend more. The budget only stops the next run of the same Delegate.

governed = Delegate(model=model, adapter=scripted, budget_usd=5.0)

assert governed.budget_usd == 5.0
assert governed.consumed_usd == 0.0, "No cost consumed yet"
assert governed.budget_remaining == 5.0

# ── 5. Event types ──────────────────────────────────────────────────
# Delegate.run() yields typed events, not raw strings:
#
#   TextDelta       — the next piece of text from the model
#   TurnComplete    — the model finished; carries the full text and usage
#   BudgetExhausted — the estimated cost has reached the budget
#   ErrorEvent      — an error occurred
#
# (Tool events are covered in 04-agents/01_delegate.py.)

assert issubclass(TextDelta, DelegateEvent)
assert issubclass(TurnComplete, DelegateEvent)
assert issubclass(BudgetExhausted, DelegateEvent)
assert issubclass(ErrorEvent, DelegateEvent)

# ── 6. run() — async streaming interface ────────────────────────────
# The primary interface. It is an async generator, so use `async for`.


async def ask(agent: Delegate, prompt: str) -> list[DelegateEvent]:
    """Print the reply as it arrives and return all the events."""
    events = []
    async for event in agent.run(prompt):
        events.append(event)
        if isinstance(event, TextDelta):
            print(event.text, end="")
        elif isinstance(event, TurnComplete):
            used = event.usage
            print(f"\nTokens: {used['prompt_tokens']} + {used['completion_tokens']}")
        elif isinstance(event, BudgetExhausted):
            print("Budget used up")
        elif isinstance(event, ErrorEvent):
            print(f"Error: {event.error}")
    return events


events = asyncio.run(ask(delegate, "What is Kailash?"))

assert [e.event_type for e in events] == ["text_delta"] * 3 + ["turn_complete"]
assert events[-1].text == "Kailash runs workflows."
assert events[-1].usage["completion_tokens"] == 500

# An empty prompt gives an ErrorEvent. run() does not raise an exception.
problems = asyncio.run(ask(delegate, ""))
assert isinstance(problems[0], ErrorEvent)
assert problems[0].error == "Empty prompt"

# ── 7. run_sync() — synchronous convenience ────────────────────────
# For scripts that don't need streaming. It returns the full text.
# It raises RuntimeError if the run fails or the budget is used up.
# It does not work inside a notebook, where an event loop is already
# running. There, use `async for event in delegate.run(...)`.

answer = governed.run_sync("What is Kailash?")
assert answer == "Kailash runs workflows."
assert governed.consumed_usd > 0.0, "The run added to the cost estimate"

# ── 8. Edge case: budget validation ─────────────────────────────────

try:
    Delegate(model=model, adapter=scripted, budget_usd=-1.0)
    assert False, "Negative budget should raise ValueError"
except ValueError as e:
    assert "non-negative" in str(e).lower()

try:
    Delegate(model=model, adapter=scripted, budget_usd=float("inf"))
    assert False, "Infinite budget should raise ValueError"
except ValueError as e:
    assert "finite" in str(e).lower()

# ── 9. Edge case: model from environment ────────────────────────────
# If you leave the model out, Delegate reads DEFAULT_LLM_MODEL itself.

env_delegate = Delegate(adapter=scripted)
assert env_delegate.model == os.environ.get("DEFAULT_LLM_MODEL", "")

# ── 10. Using a real model ──────────────────────────────────────────
# get_adapter_for_model() picks the provider from the start of the model
# name and reads that provider's key from the environment.
#
# Always pass the adapter. Without one, Delegate uses the OpenAI adapter
# for every model name, and raises ValueError if OPENAI_API_KEY is not set.

KEY_NAMES = {
    "claude-": ["ANTHROPIC_API_KEY"],
    "gemini-": ["GOOGLE_API_KEY", "GEMINI_API_KEY"],
}


def has_key(model_name: str) -> bool:
    """Is there an API key for this model's provider?"""
    names = ["OPENAI_API_KEY"]
    for prefix, provider_names in KEY_NAMES.items():
        if model_name.startswith(prefix):
            names = provider_names
    return any(os.environ.get(name) for name in names)


live_model = os.environ.get("DEFAULT_LLM_MODEL", "")

if live_model and has_key(live_model):
    live = Delegate(
        model=live_model,
        adapter=get_adapter_for_model(live_model),
        budget_usd=0.10,
    )
    print("Live reply:", live.run_sync("In one short sentence, what is a workflow?"))
else:
    print("Live call skipped: set DEFAULT_LLM_MODEL and its API key in .env to try it.")

print("PASS: 03-kaizen/02_delegate")
