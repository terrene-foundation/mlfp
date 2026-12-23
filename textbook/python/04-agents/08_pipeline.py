# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
# ════════════════════════════════════════════════════════════════════════
# Kailash SDK Textbook — Agents / Pipeline Composition
# ════════════════════════════════════════════════════════════════════════
# OBJECTIVE: Compose agents into multi-agent pipelines
# LEVEL: Advanced
# PARITY: Equivalent — Rust has orchestration runtime with pipeline patterns
# VALIDATES: Pipeline, Pipeline.sequential(), Pipeline.router(),
#            Pipeline.parallel(), Pipeline.ensemble(), Pipeline.supervisor_worker(),
#            SequentialPipeline, Pipeline.to_agent()
#
# Run: uv run python textbook/python/04-agents/08_pipeline.py
# ════════════════════════════════════════════════════════════════════════
"""

from __future__ import annotations

import os

from dotenv import load_dotenv

load_dotenv()

from kaizen_agents.patterns.pipeline import Pipeline, SequentialPipeline
from kaizen.core.base_agent import BaseAgent, BaseAgentConfig
from kaizen import InputField, OutputField, Signature

# "offline-demo" is only a label for when no model is configured.
model = os.environ.get("DEFAULT_LLM_MODEL", "offline-demo")

# ── 1. Pipeline — abstract base class ─────────────────────────────────
# Pipeline is the composable abstraction for multi-agent workflows.
# It provides:
#   .run(**inputs)  -> execute the pipeline
#   .to_agent()     -> convert pipeline to a BaseAgent for composition
#
# Static factory methods create specific pipeline patterns:
#   Pipeline.sequential()       -> linear agent chain
#   Pipeline.router()           -> intelligent request routing
#   Pipeline.parallel()         -> concurrent execution
#   Pipeline.ensemble()         -> multi-perspective collaboration
#   Pipeline.supervisor_worker() -> delegated task execution
#   Pipeline.blackboard()       -> iterative specialist collaboration
#   Pipeline.consensus()        -> democratic voting
#   Pipeline.debate()           -> adversarial reasoning
#   Pipeline.handoff()          -> tier escalation

# ── 2. Custom Pipeline subclass ───────────────────────────────────────
# Pipelines implement run() with multi-step logic.


class DataProcessingPipeline(Pipeline):
    """Example: a three-step data processing pipeline."""

    def run(self, **inputs):
        data = inputs.get("data", "")
        # Step 1: Clean
        cleaned = data.strip().lower()
        # Step 2: Transform
        transformed = cleaned.replace(" ", "_")
        # Step 3: Validate
        is_valid = len(transformed) > 0
        return {
            "original": data,
            "cleaned": cleaned,
            "transformed": transformed,
            "valid": is_valid,
        }


pipeline = DataProcessingPipeline()
result = pipeline.run(data="  Hello World  ")

assert result["original"] == "  Hello World  "
assert result["cleaned"] == "hello world"
assert result["transformed"] == "hello_world"
assert result["valid"] is True

# ── 3. Pipeline.to_agent() — pipeline as agent ────────────────────────
# Convert any pipeline into a BaseAgent for use in larger orchestrations.
# This enables composition: pipelines within pipelines.

agent = pipeline.to_agent(
    name="data_processor",
    description="Cleans and transforms data",
)

assert isinstance(agent, BaseAgent)
assert agent.agent_id == "data_processor"

# The agent delegates to the pipeline's run()
agent_result = agent.run(data="  Test Input  ")
assert agent_result["transformed"] == "test_input"

# ── 4. SequentialPipeline — linear agent chain ────────────────────────
# SequentialPipeline executes agents in order, passing each agent's
# output as input to the next agent.
#
# Input -> [Agent 1] -> [Agent 2] -> [Agent 3] -> Output


# Create minimal agents for testing
class StepAgent(BaseAgent):
    """Minimal agent that adds a step marker to input."""

    def __init__(self, step_name: str):
        config = BaseAgentConfig(llm_provider="mock", model=model)

        class StepSig(Signature):
            """Process a pipeline step."""

            data: str = InputField(description="Input data")
            result: str = OutputField(description="Step output")

        super().__init__(config=config, signature=StepSig())
        self.step_name = step_name

    def run(self, **inputs):
        data = inputs.get("data", inputs.get("result", "start"))
        return {
            "result": f"{data} -> {self.step_name}",
            "data": f"{data} -> {self.step_name}",
        }


agent_a = StepAgent("extract")
agent_b = StepAgent("transform")
agent_c = StepAgent("load")

# Create sequential pipeline via factory method
seq_pipeline = Pipeline.sequential(agents=[agent_a, agent_b, agent_c])

assert isinstance(seq_pipeline, SequentialPipeline)
assert len(seq_pipeline.agents) == 3

# Execute the sequential pipeline
seq_result = seq_pipeline.run(data="raw_data")

assert "final_output" in seq_result
assert "intermediate_results" in seq_result
assert len(seq_result["intermediate_results"]) == 3

# Each step is recorded
steps = seq_result["intermediate_results"]
assert steps[0]["step"] == 1
assert steps[0]["agent"] == "StepAgent"
assert steps[1]["step"] == 2
assert steps[2]["step"] == 3

# ── 5. SequentialPipeline.to_agent() — composable ─────────────────────
# Sequential pipelines can also be converted to agents.

seq_agent = seq_pipeline.to_agent(name="etl_pipeline")
assert isinstance(seq_agent, BaseAgent)

# ── 6. Pipeline.router() — intelligent routing ────────────────────────
# Sends each request to one of the agents. Routing strategies:
#   "semantic"    -> compares the task with what each agent says it can do
#                    (the default; it asks a model, so it needs an API key)
#   "round-robin" -> takes the agents in turn
#   "random"      -> random selection
#
# Round-robin needs no model, so we can run it here.

router = Pipeline.router(
    agents=[agent_a, agent_b, agent_c],
    routing_strategy="round-robin",
)
routed = [router.run(task="Process", data="x")["result"] for _ in range(4)]
assert routed == ["x -> extract", "x -> transform", "x -> load", "x -> extract"]

# ── 7. Pipeline.parallel() — concurrent execution ─────────────────────
# Gives the same input to all agents at the same time, then combines the
# results. The aggregator is optional. Without it you get {"results": [...]}.


def combine_results(results: list[dict]) -> dict:
    """Join the separate results into one."""
    return {"combined": sorted(r["result"] for r in results)}


parallel_pipeline = Pipeline.parallel(
    agents=[agent_a, agent_b, agent_c],
    aggregator=combine_results,
    max_workers=3,
    timeout=30.0,
)
parallel_result = parallel_pipeline.run(data="x")
assert parallel_result["combined"] == ["x -> extract", "x -> load", "x -> transform"]

# ── 8. Pipeline.ensemble() — multi-perspective ────────────────────────
# Selects top-k agents with best capability matches (via A2A),
# executes them, then synthesizes perspectives into a unified result.
#
# pipeline = Pipeline.ensemble(
#     agents=[code_agent, data_agent, writing_agent, research_agent],
#     synthesizer=synthesis_agent,
#     discovery_mode="a2a",  # or "all"
#     top_k=3,
# )

# ── 9. Pipeline.supervisor_worker() — delegated execution ─────────────
# Supervisor delegates tasks to workers with A2A semantic matching.
# The supervisor must be a SupervisorAgent and the workers WorkerAgents
# (see 10_orchestration_patterns.py).
#
# pattern = Pipeline.supervisor_worker(
#     supervisor=supervisor_agent,
#     workers=[code_expert, data_expert, writing_expert],
#     selection_mode="semantic",  # or "round-robin"
# )
#
# tasks = pattern.delegate("Process 100 documents")
# results = pattern.aggregate_results(tasks[0]["request_id"])

# ── 10. Pipeline.blackboard() — iterative specialists ─────────────────
# Maintains shared state, iteratively selects specialists based on
# evolving needs, and uses a controller to determine completion.
#
# pipeline = Pipeline.blackboard(
#     specialists=[solver, analyst, optimizer, validator],
#     controller=controller_agent,
#     selection_mode="semantic",
#     max_iterations=5,
# )

# ── 11. Pipeline pattern summary ──────────────────────────────────────
# Each pattern serves a different coordination need.
#
# consensus, debate and handoff build their own agents. In this version of
# the SDK they do not use the agents you pass in:
#   - consensus creates one voter per agent in your list, plus a proposer
#     and an aggregator
#   - handoff creates one tier per agent in your list
#   - debate ignores your list and judge. It always creates 3 agents:
#     a proponent, an opponent and a judge
# To configure those patterns, see 10_orchestration_patterns.py.

five_agents = [StepAgent(f"step_{i}") for i in range(5)]
assert len(Pipeline.consensus(agents=five_agents).get_agents()) == 5 + 2
assert len(Pipeline.handoff(agents=five_agents).get_agents()) == 5
assert len(Pipeline.debate(agents=five_agents).get_agents()) == 3

# The table counts all agents in the finished pattern. N is the number of
# agents, specialists, workers, voters or tiers.
#
# | Pattern           | Use Case                          | Agents         |
# |-------------------|-----------------------------------|----------------|
# | sequential        | Linear processing chain           | N              |
# | router            | Best-agent selection              | N              |
# | parallel          | Concurrent independent tasks      | N              |
# | ensemble          | Multi-perspective synthesis       | N + 1          |
# | supervisor_worker | Delegated task management         | N workers + 1  |
# | blackboard        | Iterative specialist refinement   | N + 1          |
# | consensus         | Democratic voting                 | N voters + 2   |
# | debate            | Adversarial argument evaluation   | 3 (fixed)      |
# | handoff           | Tier-based escalation             | N tiers        |
#
# supervisor_worker has only the supervisor as an extra agent here. The
# create_supervisor_worker_pattern() function in 10_orchestration_patterns.py
# also adds a coordinator, so there the count is N workers + 2.

print("PASS: 04-agents/08_pipeline")
