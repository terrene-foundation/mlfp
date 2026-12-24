# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
# ════════════════════════════════════════════════════════════════════════
# Kailash SDK Textbook — Kaizen / Cost Tracking and Budgets
# ════════════════════════════════════════════════════════════════════════
# OBJECTIVE: Track LLM costs and enforce budget limits on agents
# LEVEL: Advanced
# PARITY: Full — Rust has cost module with same budget semantics
# VALIDATES: Delegate budget_usd, consumed_usd, budget_remaining,
#            cost estimation, BudgetExhausted event
#
# No API key is needed. A scripted adapter stands in for the model.
#
# Run: uv run python textbook/python/03-kaizen/05_cost_tracking.py
# ════════════════════════════════════════════════════════════════════════
"""

from __future__ import annotations

import asyncio
import math

from kaizen_agents import Delegate
from kaizen_agents.delegate import BudgetExhausted, TurnComplete
from kaizen_agents.delegate.adapters import StreamEvent

# Cost is estimated from the start of the model name. This made-up name
# selects the "claude-" prices. It is never sent to a provider.
DEMO_MODEL = "claude-example"


class ScriptedAdapter:
    """Replays a fixed reply and reports a fixed number of tokens."""

    def __init__(self, prompt_tokens: int, completion_tokens: int) -> None:
        self.usage = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        }
        self.calls = 0

    async def stream_chat(self, messages, tools=None, **options):
        self.calls += 1
        yield StreamEvent(event_type="text_delta", content="Done.", delta_text="Done.")
        yield StreamEvent(event_type="done", content="Done.", usage=self.usage)


async def collect(delegate: Delegate, prompt: str) -> list:
    """Run the Delegate and return all its events."""
    return [event async for event in delegate.run(prompt)]


# ── 1. Budget-tracked Delegate ──────────────────────────────────────
# budget_usd sets a budget in US dollars. Three properties show its state.

delegate = Delegate(
    model=DEMO_MODEL,
    adapter=ScriptedAdapter(prompt_tokens=1000, completion_tokens=500),
    budget_usd=1.0,
)

assert delegate.budget_usd == 1.0
assert delegate.consumed_usd == 0.0, "Starts at zero"
assert delegate.budget_remaining == 1.0

# ── 2. How cost is estimated ────────────────────────────────────────
# When a run finishes, the Delegate turns its tokens into an estimated cost.
# This is an approximation for budgets, not billing data.
#
# For "claude-" names the table says $3 per 1M input tokens and $15 per
# 1M output tokens. So 1000 prompt tokens + 500 completion tokens cost:
#   input  = 1000 / 1_000_000 * $3  = $0.0030
#   output =  500 / 1_000_000 * $15 = $0.0075
#   total  = $0.0105


def estimate_cost(prompt_tokens: int, completion_tokens: int) -> float:
    """The Delegate's sum, written out for the "claude-" prices."""
    return (prompt_tokens * 3.0 + completion_tokens * 15.0) / 1_000_000


events = asyncio.run(collect(delegate, "Summarise this report."))
assert isinstance(events[-1], TurnComplete)

assert math.isclose(delegate.consumed_usd, 0.0105)
assert math.isclose(delegate.consumed_usd, estimate_cost(1000, 500))
assert math.isclose(delegate.budget_remaining, 1.0 - 0.0105)

# Note: use a new Delegate for each task if you need this figure to be
# accurate. When you call run() again on the same Delegate, it adds the
# token total of the whole session again, not only the new tokens. The
# estimate is then higher than the real cost. But a new Delegate starts at
# zero, so keep your own total for all tasks (section 6).

reused = Delegate(
    model=DEMO_MODEL,
    adapter=ScriptedAdapter(prompt_tokens=1000, completion_tokens=500),
    budget_usd=1.0,
)
for _ in range(2):
    asyncio.run(collect(reused, "Same question"))
assert math.isclose(reused.consumed_usd, 0.0315), "Two runs cost only $0.0210"

# ── 3. BudgetExhausted event ────────────────────────────────────────
# The budget is compared with the cost of the runs that have FINISHED.
# So the run that crosses the limit still completes, and may cost more than
# the budget. The next run of the same Delegate is refused before the model
# is called.

adapter = ScriptedAdapter(prompt_tokens=1000, completion_tokens=500)
small = Delegate(model=DEMO_MODEL, adapter=adapter, budget_usd=0.01)

first = asyncio.run(collect(small, "First question"))
assert isinstance(first[-1], TurnComplete), "Completes, although it costs $0.0105"
assert small.consumed_usd > small.budget_usd
assert small.budget_remaining == 0.0, "Never goes below zero"

second = asyncio.run(collect(small, "Second question"))
assert len(second) == 1
assert isinstance(second[0], BudgetExhausted)
assert second[0].budget_usd == 0.01
assert math.isclose(second[0].consumed_usd, 0.0105)
assert adapter.calls == 1, "The model was not called again"

# run() reports this as an event. run_sync() raises RuntimeError instead.
try:
    small.run_sync("Third question")
    assert False, "run_sync() should raise when the budget is used up"
except RuntimeError as e:
    assert "Budget exhausted" in str(e)

# ── 4. No budget = unlimited ────────────────────────────────────────

unlimited = Delegate(model=DEMO_MODEL, adapter=adapter)
assert unlimited.budget_usd is None, "No budget cap"
assert unlimited.budget_remaining is None

# ── 5. Budget validation ────────────────────────────────────────────
# Budget must be finite and non-negative

try:
    Delegate(model=DEMO_MODEL, adapter=adapter, budget_usd=-0.01)
    assert False, "Negative budget should fail"
except ValueError as e:
    assert "non-negative" in str(e)

try:
    Delegate(model=DEMO_MODEL, adapter=adapter, budget_usd=float("nan"))
    assert False, "NaN budget should fail"
except ValueError as e:
    assert "finite" in str(e)

# A zero budget is valid. The first run is refused straight away.
zero_budget = Delegate(model=DEMO_MODEL, adapter=adapter, budget_usd=0.0)
refused = asyncio.run(collect(zero_budget, "Hello"))
assert isinstance(refused[0], BudgetExhausted)

# ── 6. Production pattern: keep your own total ──────────────────────
# In production, create a new Delegate per request. Each one starts at zero
# and runs once, so its budget_usd would never refuse a request. Keep your own
# total for all requests, and check it before each one.
#
# This is a help, not a hard limit. The request that crosses the limit still
# completes, and so do requests that run at the same time. Limit the size of a
# single run with max_turns. A real app keeps the total in a database, because
# a variable is lost when the program stops.

TOTAL_BUDGET_USD = 0.003
total_spent_usd = 0.0


async def handle_request(prompt: str) -> str:
    """Answer one request, unless the total budget is used up."""
    global total_spent_usd
    if total_spent_usd >= TOTAL_BUDGET_USD:
        return "The total budget is used up"
    request_delegate = Delegate(
        model=DEMO_MODEL,
        adapter=ScriptedAdapter(prompt_tokens=200, completion_tokens=100),
        max_turns=5,
    )
    answer = "No answer"
    async for event in request_delegate.run(prompt):
        if isinstance(event, TurnComplete):
            answer = event.text
    total_spent_usd += request_delegate.consumed_usd
    return answer


# Each request costs an estimated $0.0021. The second one crosses the limit
# and still completes. The third one is refused.
answers = [asyncio.run(handle_request("Hello")) for _ in range(3)]
assert answers == ["Done.", "Done.", "The total budget is used up"]
assert math.isclose(total_spent_usd, 0.0042)

print("PASS: 03-kaizen/05_cost_tracking")
