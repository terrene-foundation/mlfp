# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
# ════════════════════════════════════════════════════════════════════════
# Kailash SDK Textbook — Integration / PACT-Governed Agent Pipeline
# ════════════════════════════════════════════════════════════════════════
# OBJECTIVE: Combine PACT governance + Kaizen agents + ML engines
# LEVEL: Advanced
# PARITY: Python-only (full stack integration)
# VALIDATES: GovernanceEngine, GovernanceContext, PactGovernedAgent,
#            GovernedSupervisor
#
# Run: uv run python textbook/python/08-integration/04_governed_pipeline.py
# ════════════════════════════════════════════════════════════════════════
"""

from __future__ import annotations

import asyncio
import os

import polars as pl
from dotenv import load_dotenv

load_dotenv()

from kailash.trust import ConfidentialityLevel, TrustPosture
from kailash.trust.pact import (
    Address,
    GovernanceBlockedError,
    GovernanceEngine,
    GovernanceHeldError,
    KnowledgeItem,
    PactGovernedAgent,
    RoleClearance,
    RoleDefinition,
    RoleEnvelope,
    VettingStatus,
)
from kailash.trust.pact.config import (
    ConstraintEnvelopeConfig,
    DepartmentConfig,
    FinancialConstraintConfig,
    OperationalConstraintConfig,
    OrgDefinition,
    TeamConfig,
)
from kailash_ml import DataExplorer
from kaizen_agents import GovernedSupervisor

# ── 1. The governance + agent pattern ───────────────────────────────
# Every agent works inside limits that people set:
#
#   GovernanceEngine      holds the organization, clearances and envelopes
#   GovernanceContext     a read-only copy of one role's limits
#   PactGovernedAgent     checks every tool call with the engine first
#   GovernedSupervisor    runs the work and tracks the budget
#
# This stops an agent that tries to:
#   - read data above its clearance level, if you call check_access() first
#   - use a tool that its envelope does not allow
#   - run one action that costs more than its envelope allows
#   - change its own limits
#
# It does not limit the total cost. The engine looks at one action at a time,
# and uses the cost that you declare. So keep your own total.

# ── 2. Organization structure ───────────────────────────────────────
# PACT addresses use D (department), T (team) and R (role). Every D and T
# is followed by the R that heads it.

org = OrgDefinition(
    org_id="ml-platform",
    name="ML Platform",
    departments=[DepartmentConfig(department_id="data-science", name="Data Science")],
    teams=[TeamConfig(id="ml-eng", name="ML Engineering", workspace="ws")],
    roles=[
        RoleDefinition(
            role_id="head-ds",
            name="Head of Data Science",
            is_primary_for_unit="data-science",
        ),
        RoleDefinition(
            role_id="ml-agent",
            name="Senior ML Engineer (agent)",
            reports_to_role_id="head-ds",
            is_primary_for_unit="ml-eng",
        ),
    ],
)

engine = GovernanceEngine(org)

AGENT = "D1-R1-T1-R1"  # Department 1, its head, team 1, its head
addr = Address.parse(AGENT)
assert addr.depth == 4
assert engine.get_node(AGENT).name == "Senior ML Engineer (agent)"

# ── 3. Set the agent's clearance and envelope ───────────────────────

engine.grant_clearance(
    AGENT,
    RoleClearance(
        role_address=AGENT,
        max_clearance=ConfidentialityLevel.CONFIDENTIAL,
        vetting_status=VettingStatus.ACTIVE,
    ),
)
engine.set_role_envelope(
    RoleEnvelope(
        id="re-ml-agent",
        defining_role_address="D1-R1",  # The head of the department decides
        target_role_address=AGENT,
        envelope=ConstraintEnvelopeConfig(
            id="env-ml-agent",
            confidentiality_clearance=ConfidentialityLevel.CONFIDENTIAL,
            financial=FinancialConstraintConfig(
                max_spend_usd=50.0,
                requires_approval_above_usd=20.0,
            ),
            operational=OperationalConstraintConfig(
                allowed_actions=["profile_data", "train_model"],
                blocked_actions=["delete_model"],
            ),
        ),
    )
)

# ── 4. PactGovernedAgent — check first, then run ────────────────────
# Register each tool with its expected cost in USD. The engine compares
# that cost with the envelope before the tool runs. It does not measure the
# real cost, and it does not add up the costs of several actions.
#
# A cost above 80% of max_spend_usd is only "flagged". The agent then runs the
# tool, although the engine has not checked the later limits. So keep
# requires_approval_above_usd below 80% of max_spend_usd, as above: such a
# cost is then held for a person.

agent = PactGovernedAgent(engine, AGENT, posture=TrustPosture.SUPERVISED)
agent.register_tool("profile_data", cost=0.10)
agent.register_tool("train_model", cost=30.0)
agent.register_tool("delete_model")

# agent.context is a GovernanceContext. It is frozen: the agent can read
# its limits but cannot change them.
context = agent.context
assert context.allowed_actions == frozenset({"profile_data", "train_model"})
assert context.effective_clearance_level == ConfidentialityLevel.CONFIDENTIAL

try:
    context.posture = TrustPosture.AUTONOMOUS  # type: ignore[misc]
    assert False, "Should raise FrozenInstanceError"
except AttributeError:
    pass  # Expected: an agent cannot raise its own posture

# ── 5. The three answers: run, ask a person, stop ───────────────────

calls: list[str] = []


def tool(name: str):
    """Return a stand-in tool that records its own call."""
    return lambda: calls.append(name)


# Allowed: in the envelope and cheap.
agent.execute_tool("profile_data", _tool_fn=tool("profile_data"))

# Held: allowed, but 30 USD is above the approval limit of 20 USD.
try:
    agent.execute_tool("train_model", _tool_fn=tool("train_model"))
    assert False, "Should raise GovernanceHeldError"
except GovernanceHeldError as e:
    assert e.verdict.level == "held"  # A person must approve this

# Blocked: the envelope forbids it.
try:
    agent.execute_tool("delete_model", _tool_fn=tool("delete_model"))
    assert False, "Should raise GovernanceBlockedError"
except GovernanceBlockedError as e:
    assert e.verdict.level == "blocked"

# Blocked: nobody registered this tool, so the default answer is no.
try:
    agent.execute_tool("send_email", _tool_fn=tool("send_email"))
    assert False, "Should raise GovernanceBlockedError"
except GovernanceBlockedError as e:
    assert "not governance-registered" in e.verdict.reason

assert calls == ["profile_data"], "Held and blocked tools never ran"

# ── 6. Check access to the data ─────────────────────────────────────
# The envelope controls actions. The clearance controls data.

credit_data = KnowledgeItem(
    item_id="credit-applications",
    classification=ConfidentialityLevel.CONFIDENTIAL,
    owning_unit_address="D1",
)
board_plan = KnowledgeItem(
    item_id="board-plan",
    classification=ConfidentialityLevel.SECRET,
    owning_unit_address="D1",
)

assert engine.check_access(AGENT, credit_data, context.posture).allowed is True

denied = engine.check_access(AGENT, board_plan, context.posture)
assert denied.allowed is False
assert denied.step_failed == 2  # SECRET is above the agent's clearance

# ── 7. GovernedSupervisor — run the work and track the budget ───────
# The supervisor calls execute_node to do the work. Ours checks the data,
# then profiles it with a kailash-ml engine through the governed agent.
# No model is called, so this needs no API key. In a full agent, a model
# would choose which tool to use at this point.

applications = pl.DataFrame(
    {
        "income": [52_000.0, 61_000.0, None, 48_000.0],
        "defaulted": [0, 0, 1, 1],
    }
)


async def execute_node(spec, inputs) -> dict:
    if not engine.check_access(AGENT, credit_data, context.posture).allowed:
        raise PermissionError(credit_data.item_id)
    profile = await agent.execute_tool(
        "profile_data", _tool_fn=lambda: DataExplorer().profile(applications)
    )
    return {
        "result": {"rows": profile.n_rows, "missing": profile.columns[0].null_count},
        "cost": 0.10,
    }


supervisor = GovernedSupervisor(
    # Only a label here, because execute_node calls no model.
    model=os.environ.get("DEFAULT_LLM_MODEL") or "offline-demo",
    budget_usd=1.0,
    tools=["profile_data"],
    data_clearance="confidential",
)
result = asyncio.run(
    supervisor.run("Profile the credit applications", execute_node=execute_node)
)

assert result.success is True
assert list(result.results.values()) == [{"rows": 4, "missing": 1}]
assert abs(result.budget_consumed - 0.10) < 1e-9
assert result.budget_allocated == 1.0
assert len(result.audit_trail) > 0  # A record of what happened

print("PASS: 08-integration/04_governed_pipeline")
