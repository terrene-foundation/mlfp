# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
# ════════════════════════════════════════════════════════════════════════
# Kailash SDK Textbook — Integration / Agent with ML Tools
# ════════════════════════════════════════════════════════════════════════
# OBJECTIVE: Give a Kaizen agent access to ML engines as tools
# LEVEL: Advanced
# PARITY: Python-only (full stack integration)
# VALIDATES: Signature, ToolRegistry, DataExplorer as a tool, Delegate,
#            MLToolProtocol, AgentInfusionProtocol
#
# Run: uv run python textbook/python/08-integration/03_agent_with_tools.py
# ════════════════════════════════════════════════════════════════════════
"""

from __future__ import annotations

import asyncio
import json
import os

import polars as pl
from dotenv import load_dotenv

load_dotenv()

from kailash_ml import DataExplorer
from kailash_ml.types import AgentInfusionProtocol, MLToolProtocol
from kaizen import InputField, OutputField, Signature
from kaizen_agents import Delegate
from kaizen_agents.delegate import ErrorEvent, TextDelta, ToolCallStart
from kaizen_agents.delegate.adapters import get_adapter_for_model
from kaizen_agents.delegate.loop import ToolRegistry

# ── 1. Define the agent's signature ─────────────────────────────────
# A signature describes the job: what goes in and what must come out. This
# one is a separate example. The live agent in section 6 does not read it.


class DataAnalystSignature(Signature):
    """You are a data analyst with access to ML tools.
    Use the available tools to explore data and build insights."""

    __intent__ = "Analyze datasets and provide actionable insights"
    __guidelines__ = [
        "Always profile data before analysis",
        "Use profile_data to look at one dataset",
        "Use compare_data to find differences between two datasets",
        "Stay within budget",
    ]

    question: str = InputField(description="Analysis question")
    dataset_name: str = InputField(description="Name of the dataset to analyze")
    analysis: str = OutputField(description="Detailed analysis with findings")
    recommendations: str = OutputField(description="Actionable recommendations")


assert "question" in DataAnalystSignature._signature_inputs
assert "analysis" in DataAnalystSignature._signature_outputs

# ── 2. Wrap ML engines as tools ─────────────────────────────────────
# A tool is an async function that returns text. Here each tool calls the
# DataExplorer engine and returns a short JSON summary. Keep the summary
# short: the model reads all of it, and every token costs money.
#
# The agent sends a dataset NAME, not the data. So it can only reach the
# datasets that you put in this dictionary.

DATASETS = {
    "flats_2023": pl.DataFrame(
        {
            "price": [410_000.0, 455_000.0, None, 520_000.0, 398_000.0],
            "area_sqm": [67.0, 82.0, 90.0, 104.0, 65.0],
        }
    ),
    "flats_2024": pl.DataFrame(
        {
            "price": [450_000.0, 498_000.0, 560_000.0, 575_000.0, 431_000.0],
            "area_sqm": [67.0, 84.0, 93.0, 104.0, 66.0],
        }
    ),
}


async def profile_data(dataset: str) -> str:
    """Summarize each column of one dataset."""
    profile = await DataExplorer().profile(DATASETS[dataset])
    return json.dumps(
        {
            "rows": profile.n_rows,
            "columns": [
                {"name": c.name, "mean": c.mean, "missing": c.null_count}
                for c in profile.columns
            ],
        }
    )


async def compare_data(first: str, second: str) -> str:
    """Compare the column averages of two datasets."""
    means = []
    for name in (first, second):
        profile = await DataExplorer().profile(DATASETS[name])
        means.append({c.name: c.mean for c in profile.columns})
    return json.dumps(
        {column: means[1][column] - means[0][column] for column in means[0]}
    )


# ── 3. Register the tools ───────────────────────────────────────────
# The model never sees your Python code. It sees the name, the description
# and the parameters, and decides from them WHEN to call each tool.

DATASET_NAME = {"type": "string", "enum": sorted(DATASETS)}

registry = ToolRegistry()
registry.register(
    name="profile_data",
    description="Summarize each column of one dataset",
    parameters={
        "type": "object",
        "properties": {"dataset": DATASET_NAME},
        "required": ["dataset"],
    },
    executor=profile_data,
)
registry.register(
    name="compare_data",
    description="Show how column averages change from first to second dataset",
    parameters={
        "type": "object",
        "properties": {"first": DATASET_NAME, "second": DATASET_NAME},
        "required": ["first", "second"],
    },
    executor=compare_data,
)

assert registry.tool_names == ["profile_data", "compare_data"]

# ── 4. Test the tools without a model ───────────────────────────────
# execute() is what the agent uses when the model asks for a tool. Test
# your tools this way first. It is free and needs no API key.


async def test_tools() -> None:
    summary = json.loads(
        await registry.execute("profile_data", {"dataset": "flats_2023"})
    )
    assert summary["rows"] == 5
    price = summary["columns"][0]
    assert price["name"] == "price"
    assert price["missing"] == 1

    change = json.loads(
        await registry.execute(
            "compare_data", {"first": "flats_2023", "second": "flats_2024"}
        )
    )
    assert change["price"] > 0, "Prices went up"


asyncio.run(test_tools())

# ── 5. Two protocols between agents and engines ─────────────────────
# A protocol lists the methods a class must have. kailash-ml has two:
#
#   MLToolProtocol         what an ML engine offers to an agent
#                          (predict, get_metrics, get_model_info)
#   AgentInfusionProtocol  what an agent offers to an ML engine
#                          (suggest_model, suggest_features,
#                           interpret_results, interpret_drift)
#
# You can check any object against them with isinstance().


class CreditModelTools:
    """An example class with the three methods of MLToolProtocol."""

    async def predict(self, model_name, features, *, options=None):
        return {"prediction": 0, "probabilities": [0.9, 0.1], "model_version": "1"}

    async def get_metrics(self, model_name, version=None, *, options=None):
        return {"metrics": {"accuracy": 0.91}, "version": "1"}

    async def get_model_info(self, model_name, *, options=None):
        return {"name": model_name, "stage": "production"}


assert isinstance(CreditModelTools(), MLToolProtocol)
assert not isinstance(CreditModelTools(), AgentInfusionProtocol)

# ── 6. The agent: Delegate, tools and a budget ──────────────────────
# Delegate runs the loop: ask the model, run the tool it chose, send the
# result back, repeat. Always set budget_usd, but do not treat it as a hard
# limit. Delegate adds up the estimated cost only AFTER a whole run ends.
# One run can call the model many times, so it can cost more than the
# budget. The next run of the same Delegate is then refused.
#
# Use a new Delegate for each task. When you reuse one, every run adds the
# tokens of all earlier runs again, so the estimate becomes too high. But a
# new Delegate starts at zero, so its budget does not know what earlier tasks
# cost. Keep your own total (see 03-kaizen/05_cost_tracking.py, section 6).
#
# So also set a small max_turns, and set a spending limit in your account
# with the model provider.
#
# The model follows system_prompt. Write your instructions there. They guide
# the model, but they do not guarantee what it does.
#
# get_adapter_for_model() picks the provider from the model name.

live_model = os.environ.get("DEFAULT_LLM_MODEL", "")
key_names = ["OPENAI_API_KEY"]
if live_model.startswith("claude-"):
    key_names = ["ANTHROPIC_API_KEY"]
elif live_model.startswith("gemini-"):
    key_names = ["GOOGLE_API_KEY", "GEMINI_API_KEY"]


async def ask(agent: Delegate, question: str) -> None:
    """Print the tools the agent uses, then its answer."""
    async for event in agent.run(question):
        match event:
            case ToolCallStart(name=name):
                print(f"[tool {name}]")
            case TextDelta(text=text):
                print(text, end="")
            case ErrorEvent(error=error):
                raise RuntimeError(error)
    print()


if live_model and any(os.environ.get(name) for name in key_names):
    analyst = Delegate(
        model=live_model,
        adapter=get_adapter_for_model(live_model),
        tools=registry,
        system_prompt=(
            "You are a data analyst. Use the tools to answer questions. "
            "Always profile the data before you analyze it."
        ),
        max_turns=5,
        budget_usd=0.10,
    )
    asyncio.run(ask(analyst, "How did flat prices change from 2023 to 2024?"))
else:
    print("Live call skipped: set DEFAULT_LLM_MODEL and its API key in .env to try it.")

print("PASS: 08-integration/03_agent_with_tools")
