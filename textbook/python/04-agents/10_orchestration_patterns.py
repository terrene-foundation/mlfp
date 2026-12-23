# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
# ════════════════════════════════════════════════════════════════════════
# Kailash SDK Textbook — Agents / Multi-Agent Orchestration Patterns
# ════════════════════════════════════════════════════════════════════════
# OBJECTIVE: Use formal multi-agent coordination patterns for complex workflows
# LEVEL: Advanced
# PARITY: Equivalent — Rust has orchestration primitives (protocols module)
# VALIDATES: SupervisorWorkerPattern, ConsensusPattern, DebatePattern,
#            HandoffPattern, SequentialPipelinePattern and their
#            create_*() functions
#
# No API key is needed. We build each pattern and look at its agents. The
# comments show the calls that need a real model.
#
# Run: uv run python textbook/python/04-agents/10_orchestration_patterns.py
# ════════════════════════════════════════════════════════════════════════
"""

from __future__ import annotations

import os

from dotenv import load_dotenv

load_dotenv()

from kaizen import InputField, OutputField, Signature
from kaizen.core.base_agent import BaseAgent, BaseAgentConfig
from kaizen_agents.patterns.patterns import (
    # Supervisor-Worker
    SupervisorWorkerPattern,
    SupervisorAgent,
    WorkerAgent,
    CoordinatorAgent,
    create_supervisor_worker_pattern,
    # Consensus
    ConsensusPattern,
    ProposerAgent,
    VoterAgent,
    AggregatorAgent,
    create_consensus_pattern,
    # Debate
    DebatePattern,
    ProponentAgent,
    OpponentAgent,
    JudgeAgent,
    create_debate_pattern,
    # Handoff
    HandoffPattern,
    HandoffAgent,
    create_handoff_pattern,
    # Sequential Pipeline
    SequentialPipelinePattern,
    create_sequential_pipeline,
    # Base
    BaseMultiAgentPattern,
)

# "offline-demo" is only a label for when no model is configured.
model = os.environ.get("DEFAULT_LLM_MODEL", "offline-demo")

# "mock" is an offline provider. For real use, name your provider here,
# for example "openai" or "anthropic".
settings = {"llm_provider": "mock", "model": model}

# ── 1. Pattern hierarchy ────────────────────────────────────────────
# All patterns inherit from BaseMultiAgentPattern, which provides:
#   - get_agents() and get_agent_ids()  -> who takes part
#   - shared_memory                     -> where the agents leave results
#   - validate_pattern()                -> is the pattern complete?

assert issubclass(SupervisorWorkerPattern, BaseMultiAgentPattern)
assert issubclass(ConsensusPattern, BaseMultiAgentPattern)
assert issubclass(DebatePattern, BaseMultiAgentPattern)
assert issubclass(HandoffPattern, BaseMultiAgentPattern)
assert issubclass(SequentialPipelinePattern, BaseMultiAgentPattern)

# Each pattern has a create_*() function that builds the agents for you.
# Use it instead of creating SupervisorAgent, VoterAgent and so on yourself:
# creating those classes directly is deprecated.

# ── 2. Supervisor-Worker Pattern ────────────────────────────────────
# A supervisor splits a request into tasks. Workers do the tasks. The
# supervisor then combines the results. A coordinator watches progress.
#
# Use case: Complex analysis split across several agents.

team = create_supervisor_worker_pattern(num_workers=2, **settings)

assert isinstance(team.supervisor, SupervisorAgent)
assert all(isinstance(worker, WorkerAgent) for worker in team.workers)
assert isinstance(team.coordinator, CoordinatorAgent)
assert team.get_agent_ids() == [
    "supervisor_1",
    "worker_1",
    "worker_2",
    "coordinator_1",
]
assert team.validate_pattern() is True

# With a real model:
#
#   tasks = team.delegate("Analyze and model the dataset", num_tasks=2)
#   for worker in team.workers:
#       for task in worker.get_assigned_tasks():
#           worker.execute_task(task)
#   report = team.aggregate_results(tasks[0]["request_id"])
#   print(report["final_result"])

# ── 3. Consensus Pattern ───────────────────────────────────────────
# One agent makes a proposal, several agents vote on it, and an aggregator
# reports the decision. Each voter can judge from its own point of view.
#
# Use case: Model selection — should we adopt the proposed model?

panel = create_consensus_pattern(
    voter_perspectives=["accuracy", "cost", "fairness"],
    **settings,
)

assert isinstance(panel.proposer, ProposerAgent)
assert all(isinstance(voter, VoterAgent) for voter in panel.voters)
assert [voter.perspective for voter in panel.voters] == ["accuracy", "cost", "fairness"]
assert isinstance(panel.aggregator, AggregatorAgent)

# With a real model:
#
#   proposal = panel.create_proposal("Which model for credit scoring?")
#   for voter in panel.voters:
#       voter.vote(proposal)
#   decision = panel.determine_consensus(proposal["proposal_id"])
#   print(decision["consensus_reached"], decision["final_decision"])

# ── 4. Debate Pattern ──────────────────────────────────────────────
# Adversarial: proponent argues FOR, opponent argues AGAINST,
# judge decides. Forces robust reasoning through challenge.
#
# Use case: Risk assessment — proponent argues the model is safe,
# opponent challenges with failure scenarios, judge decides.

debate = create_debate_pattern(**settings)

assert isinstance(debate.proponent, ProponentAgent)
assert isinstance(debate.opponent, OpponentAgent)
assert isinstance(debate.judge, JudgeAgent)

# With a real model:
#
#   result = debate.debate("Should we deploy the credit model?", rounds=2)
#   print(result["judgment"]["winner"], result["judgment"]["reasoning"])

# ── 5. Handoff Pattern ─────────────────────────────────────────────
# Agents are arranged in tiers, like a support desk. Tier 1 looks at the
# task first. If it cannot handle the task, the next tier gets it.
#
# Use case: Let a cheap model answer easy questions, and pass only the hard
# ones to a stronger model. tier_configs sets the options for each tier.

desk = create_handoff_pattern(
    num_tiers=3,
    tier_configs={3: {"temperature": 0.0}},
    **settings,
)

assert sorted(desk.tiers) == [1, 2, 3]
assert all(isinstance(tier, HandoffAgent) for tier in desk.tiers.values())
assert desk.tiers[3].config.temperature == 0.0, "Only tier 3 was changed"
assert desk.tiers[1].config.temperature == 0.7, "The default"

# With a real model:
#
#   result = desk.execute_with_handoff("Debug this failing job", max_tier=3)
#   print(result["final_tier"], result["escalation_count"], result["result"])

# ── 6. Sequential Pipeline Pattern ─────────────────────────────────
# Stages run in order. Each stage gets the output of the stage before it.
#
# A stage is a BaseAgent with a process_stage() method. This method returns
# the stage's output and its status. Our stages use plain Python instead of
# a model, so we can run the whole pipeline here.


class StageSignature(Signature):
    """Process one stage of a pipeline."""

    stage_input: str = InputField(description="Output of the stage before")
    stage_output: str = OutputField(description="Input for the next stage")


class TextStage(BaseAgent):
    """A pipeline stage that applies one function to the text."""

    def __init__(self, name: str, function) -> None:
        super().__init__(
            config=BaseAgentConfig(**settings),
            signature=StageSignature(),
            agent_id=name,
        )
        self.function = function

    def process_stage(self, stage_input: str, context: str = "", pipeline_id=None):
        return {
            "stage_output": self.function(stage_input),
            "stage_status": "success",
        }


pipeline = create_sequential_pipeline()
pipeline.add_stage(TextStage("clean", str.strip))
pipeline.add_stage(TextStage("shout", str.upper))
assert pipeline.get_agent_ids() == ["clean", "shout"]

outcome = pipeline.execute_pipeline("  market opportunity ")
assert outcome["final_output"] == "MARKET OPPORTUNITY"
assert outcome["stage_count"] == 2
assert outcome["status"] == "success"

# ── 7. Choosing the right pattern ───────────────────────────────────
# | Pattern     | Best for                          | Agent count      |
# |-------------|-----------------------------------|------------------|
# | Supervisor  | Complex delegated tasks           | N workers + 2    |
# | Consensus   | High-stakes decisions             | N voters + 2     |
# | Debate      | Risk assessment, policy review    | 3 (fixed)        |
# | Handoff     | Easy tasks first, hard ones up    | N tiers          |
# | Pipeline    | Step-by-step processing           | N stages         |
#
# The supervisor count is for create_supervisor_worker_pattern(), which adds
# a supervisor and a coordinator. Pipeline.supervisor_worker(), shown in
# 08_pipeline.py, adds no coordinator, so there it is N workers + 1.

print("PASS: 04-agents/10_orchestration_patterns")
