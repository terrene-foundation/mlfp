# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
# ════════════════════════════════════════════════════════════════════════
# Kailash SDK Textbook — PACT / GovernanceEngine
# ════════════════════════════════════════════════════════════════════════
# OBJECTIVE: Use the GovernanceEngine facade for thread-safe governance
# LEVEL: Advanced
# PARITY: Full — Rust has equivalent GovernanceEngine with same API
# VALIDATES: GovernanceEngine, compile + query in one interface
#
# Run: uv run python textbook/python/06-pact/08_governance_engine.py
# ════════════════════════════════════════════════════════════════════════
"""

from __future__ import annotations

from kailash.trust import ConfidentialityLevel, TrustPosture
from kailash.trust.pact import (
    GovernanceEngine,
    GovernanceVerdict,
    KnowledgeItem,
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

# ── 1. Create an OrgDefinition ──────────────────────────────────────

org_def = OrgDefinition(
    org_id="engine-demo",
    name="Engine Demo Corp",
    departments=[
        DepartmentConfig(department_id="ops", name="Operations"),
    ],
    teams=[
        TeamConfig(id="infra", name="Infrastructure Team", workspace="ws"),
    ],
    roles=[
        RoleDefinition(
            role_id="vp-ops",
            name="VP Operations",
            is_primary_for_unit="ops",
        ),
        RoleDefinition(
            role_id="infra-lead",
            name="Infrastructure Lead",
            reports_to_role_id="vp-ops",
            is_primary_for_unit="infra",
        ),
        RoleDefinition(
            role_id="sre-1",
            name="SRE Engineer",
            reports_to_role_id="infra-lead",
        ),
    ],
)

# ── 2. Initialize GovernanceEngine ──────────────────────────────────
# The engine accepts an OrgDefinition (compiles it) or a CompiledOrg.
# It is the single entry point for all governance decisions.

engine = GovernanceEngine(org_def)

# The engine compiled the org internally
assert engine.get_org().org_id == "engine-demo"
assert "D1-R1" in engine.get_org().nodes

# ── 3. Grant clearance through the engine ───────────────────────────
# All state mutations go through the engine for thread safety.

engine.grant_clearance(
    "D1-R1",
    RoleClearance(
        role_address="D1-R1",
        max_clearance=ConfidentialityLevel.SECRET,
        vetting_status=VettingStatus.ACTIVE,
    ),
)

engine.grant_clearance(
    "D1-R1-T1-R1",
    RoleClearance(
        role_address="D1-R1-T1-R1",
        max_clearance=ConfidentialityLevel.CONFIDENTIAL,
        vetting_status=VettingStatus.ACTIVE,
    ),
)

engine.grant_clearance(
    "D1-R1-T1-R1-R1",
    RoleClearance(
        role_address="D1-R1-T1-R1-R1",
        max_clearance=ConfidentialityLevel.RESTRICTED,
        vetting_status=VettingStatus.ACTIVE,
    ),
)

# ── 4. Set role envelopes ───────────────────────────────────────────

vp_envelope = ConstraintEnvelopeConfig(
    id="env-vp-ops",
    financial=FinancialConstraintConfig(
        max_spend_usd=100000.0,
        requires_approval_above_usd=50000.0,
    ),
    operational=OperationalConstraintConfig(
        allowed_actions=["read", "write", "deploy", "approve", "provision"],
        blocked_actions=["delete_production"],
    ),
)

lead_envelope = ConstraintEnvelopeConfig(
    id="env-infra-lead",
    financial=FinancialConstraintConfig(
        max_spend_usd=10000.0,
        requires_approval_above_usd=5000.0,
    ),
    operational=OperationalConstraintConfig(
        allowed_actions=["read", "write", "deploy", "provision"],
        blocked_actions=["delete_production", "approve"],
    ),
)

engine.set_role_envelope(
    RoleEnvelope(
        id="re-vp-ops",
        defining_role_address="R1",  # Board defines VP envelope
        target_role_address="D1-R1",
        envelope=vp_envelope,
    )
)

engine.set_role_envelope(
    RoleEnvelope(
        id="re-infra-lead",
        defining_role_address="D1-R1",  # VP defines lead envelope
        target_role_address="D1-R1-T1-R1",
        envelope=lead_envelope,
    )
)

# ── 5. verify_action — the primary decision API ─────────────────────
# Combines vacancy check, envelope evaluation, gradient classification,
# and optional knowledge access check.

verdict = engine.verify_action("D1-R1-T1-R1", "deploy")

assert isinstance(verdict, GovernanceVerdict)
assert verdict.role_address == "D1-R1-T1-R1"
assert verdict.action == "deploy"

# "deploy" is in the allowed_actions, so it should be auto_approved
assert verdict.level == "auto_approved"
assert verdict.allowed is True
assert verdict.is_blocked is False

# ── 6. Blocked action ──────────────────────────────────────────────
# "delete_production" is in blocked_actions.

blocked_verdict = engine.verify_action("D1-R1-T1-R1", "delete_production")

assert blocked_verdict.level == "blocked"
assert blocked_verdict.allowed is False
assert blocked_verdict.is_blocked is True

# ── 7. verify_action with financial context ─────────────────────────
# Pass a "cost" in context to trigger financial envelope checks. The limits
# are per action. The engine keeps no running total, so keep your own.

low_cost_verdict = engine.verify_action(
    "D1-R1-T1-R1",
    "provision",
    {"cost": 100.0},
)
assert low_cost_verdict.allowed is True

# Above requires_approval_above_usd (5000) the answer is "held". The engine
# does not ask anyone: do not run the action until a person has approved it.
held_verdict = engine.verify_action("D1-R1-T1-R1", "provision", {"cost": 6000.0})
assert held_verdict.level == "held"
assert held_verdict.allowed is False

# Above max_spend_usd (10000) the action is blocked.
over_verdict = engine.verify_action("D1-R1-T1-R1", "provision", {"cost": 20000.0})
assert over_verdict.level == "blocked"

# ── 8. check_access — knowledge access through the engine ───────────
# The engine gathers clearances, KSPs, and bridges from its stores.

ops_doc = KnowledgeItem(
    item_id="doc-ops-runbook",
    classification=ConfidentialityLevel.RESTRICTED,
    owning_unit_address="D1-R1-T1",
)

decision = engine.check_access(
    role_address="D1-R1-T1-R1-R1",
    knowledge_item=ops_doc,
    posture=TrustPosture.AUTONOMOUS,
)

assert decision.allowed is True  # SRE is in the same team

# ── 9. check_access — denied when clearance is too low ─────────────
# The same five steps as can_access() decide. If the engine hits an
# error while it checks, it also answers DENY.

secret_doc = KnowledgeItem(
    item_id="doc-classified",
    classification=ConfidentialityLevel.SECRET,
    owning_unit_address="D1",
)

# SRE has RESTRICTED clearance, SECRET doc requires higher
secret_decision = engine.check_access(
    role_address="D1-R1-T1-R1-R1",
    knowledge_item=secret_doc,
    posture=TrustPosture.AUTONOMOUS,
)

assert secret_decision.allowed is False
assert secret_decision.step_failed == 2

# ── 10. GovernanceVerdict properties ────────────────────────────────

# allowed is True for "auto_approved" and also for "flagged". The engine stops
# checking when it flags a cost, so the other limits may not be met. To decide,
# compare the level with "auto_approved".
assert verdict.allowed is True
assert verdict.is_held is False
assert verdict.is_blocked is False

assert blocked_verdict.allowed is False
assert blocked_verdict.is_blocked is True
assert blocked_verdict.is_held is False

# Verdict serialization
verdict_dict = verdict.to_dict()
assert isinstance(verdict_dict, dict)
assert verdict_dict["level"] == "auto_approved"
assert verdict_dict["action"] == "deploy"
assert verdict_dict["allowed"] is True

# ── 11. Engine with pre-compiled org ────────────────────────────────
# You can pass a CompiledOrg directly to skip recompilation.

from kailash.trust.pact import compile_org

compiled = compile_org(org_def)
engine2 = GovernanceEngine(compiled)
assert engine2.get_org().org_id == "engine-demo"

# ── 12. Thread safety ───────────────────────────────────────────────
# The engine uses a lock, so many threads can share one engine.

from concurrent.futures import ThreadPoolExecutor

with ThreadPoolExecutor(max_workers=8) as pool:
    parallel = list(
        pool.map(lambda _: engine.verify_action("D1-R1-T1-R1", "deploy"), range(50))
    )

assert len(parallel) == 50
assert all(v.level == "auto_approved" for v in parallel)

# ── 13. Bad input is blocked, but a missing envelope is not ─────────
# A cost that is not a real number cannot be compared with a limit, so the
# engine blocks the action.

nan_verdict = engine.verify_action("D1-R1-T1-R1", "provision", {"cost": float("nan")})
assert nan_verdict.level == "blocked"

# Watch out: no envelope means no limits. Even an address that does not
# exist in the organization is approved, because nothing restricts it.

unknown_verdict = engine.verify_action("D99-R99", "some_action")
assert unknown_verdict.level == "auto_approved"

# So do two things. Give every role an envelope, and check that the
# address exists before you ask for a verdict.
assert engine.get_node("D99-R99") is None
assert engine.get_node("D1-R1-T1-R1") is not None

print("PASS: 06-pact/08_governance_engine")
