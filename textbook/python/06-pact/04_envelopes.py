# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
# ════════════════════════════════════════════════════════════════════════
# Kailash SDK Textbook — PACT / Operating Envelopes
# ════════════════════════════════════════════════════════════════════════
# OBJECTIVE: Create and intersect operating envelopes with monotonic tightening
# LEVEL: Intermediate
# PARITY: Full — Rust has equivalent envelope intersection semantics
# VALIDATES: RoleEnvelope, TaskEnvelope, intersect_envelopes,
#            compute_effective_envelope, MonotonicTighteningError,
#            read and write paths checked by GovernanceEngine
#
# Run: uv run python textbook/python/06-pact/04_envelopes.py
# ════════════════════════════════════════════════════════════════════════
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from kailash.trust import ConfidentialityLevel
from kailash.trust.pact import (
    GovernanceEngine,
    MonotonicTighteningError,
    RoleDefinition,
    RoleEnvelope,
    TaskEnvelope,
    compute_effective_envelope,
    intersect_envelopes,
)
from kailash.trust.pact.config import (
    CommunicationConstraintConfig,
    ConstraintEnvelopeConfig,
    DataAccessConstraintConfig,
    DepartmentConfig,
    FinancialConstraintConfig,
    OperationalConstraintConfig,
    OrgDefinition,
    TemporalConstraintConfig,
)

# ── 1. Create a ConstraintEnvelopeConfig ─────────────────────────────
# The envelope has five CARE dimensions: financial, operational, temporal,
# data_access, communication. Plus confidentiality ceiling.

cto_envelope = ConstraintEnvelopeConfig(
    id="env-cto",
    description="CTO operating envelope",
    confidentiality_clearance=ConfidentialityLevel.SECRET,
    financial=FinancialConstraintConfig(
        max_spend_usd=50000.0,
        api_cost_budget_usd=5000.0,
        requires_approval_above_usd=10000.0,
    ),
    operational=OperationalConstraintConfig(
        allowed_actions=["read", "write", "deploy", "approve"],
        blocked_actions=["delete_production"],
    ),
    data_access=DataAccessConstraintConfig(
        read_paths=["/engineering", "/shared"],
        write_paths=["/engineering", "/shared"],
    ),
)

assert cto_envelope.id == "env-cto"
assert cto_envelope.financial is not None
assert cto_envelope.financial.max_spend_usd == 50000.0
assert "deploy" in cto_envelope.operational.allowed_actions
assert "delete_production" in cto_envelope.operational.blocked_actions

# ── 2. Create a tighter envelope for a direct report ─────────────────

lead_envelope = ConstraintEnvelopeConfig(
    id="env-lead",
    description="Backend Lead operating envelope",
    confidentiality_clearance=ConfidentialityLevel.CONFIDENTIAL,
    financial=FinancialConstraintConfig(
        max_spend_usd=5000.0,
        api_cost_budget_usd=1000.0,
        requires_approval_above_usd=2000.0,
    ),
    operational=OperationalConstraintConfig(
        allowed_actions=["read", "write", "deploy"],
        blocked_actions=["delete_production", "approve"],
    ),
    data_access=DataAccessConstraintConfig(
        read_paths=["/engineering"],
        write_paths=["/engineering"],
    ),
)

# Lead has lower spend, fewer actions, narrower paths — tighter in every dimension.

# ── 3. Intersect two envelopes ───────────────────────────────────────
# intersect_envelopes() computes the most restrictive combination.
# Financial: min() of numeric limits
# Operational: intersection of allowed, union of blocked
# Data access: paths that appear in both lists, compared as exact text
# (section 13 explains how to write paths safely)

intersection = intersect_envelopes(cto_envelope, lead_envelope)

# Financial: min of spend limits
assert intersection.financial is not None
assert intersection.financial.max_spend_usd == 5000.0  # min(50000, 5000)
assert intersection.financial.api_cost_budget_usd == 1000.0  # min(5000, 1000)

# Operational: intersection of allowed, union of blocked
assert "read" in intersection.operational.allowed_actions
assert "write" in intersection.operational.allowed_actions
# "deploy" is in both allowed sets, so it stays
assert "deploy" in intersection.operational.allowed_actions
# "approve" is blocked by lead, so removed from allowed and added to blocked
assert "approve" not in intersection.operational.allowed_actions
assert "approve" in intersection.operational.blocked_actions
assert "delete_production" in intersection.operational.blocked_actions

# Data access: intersection of paths
assert "/engineering" in intersection.data_access.read_paths
# "/shared" only in CTO, not in lead, so excluded from intersection
assert "/shared" not in intersection.data_access.read_paths

# Confidentiality: min of levels
assert intersection.confidentiality_clearance == ConfidentialityLevel.CONFIDENTIAL

# ── 4. RoleEnvelope — standing boundary from supervisor ──────────────

role_env = RoleEnvelope(
    id="re-backend-lead",
    defining_role_address="D1-R1",  # CTO defines it
    target_role_address="D1-R1-T1-R1",  # for Backend Lead
    envelope=lead_envelope,
)

assert role_env.defining_role_address == "D1-R1"
assert role_env.target_role_address == "D1-R1-T1-R1"
assert role_env.version == 1

# RoleEnvelope is frozen
try:
    role_env.version = 2  # type: ignore[misc]
    assert False, "Should raise FrozenInstanceError"
except AttributeError:
    pass  # Expected: frozen=True

# ── 5. Monotonic tightening validation ───────────────────────────────
# Child envelopes should allow no more than parent envelopes. This call
# compares the limits that both envelopes set. It is not enough alone: an
# empty limit is usually not checked at all (sections 13 and 14).

# This should pass — lead_envelope is tighter than cto_envelope
RoleEnvelope.validate_tightening(
    parent_envelope=cto_envelope,
    child_envelope=lead_envelope,
)

# This should fail — trying to give child more spend than parent
wider_envelope = ConstraintEnvelopeConfig(
    id="env-too-wide",
    financial=FinancialConstraintConfig(
        max_spend_usd=100000.0,  # More than CTO's 50000
    ),
    operational=OperationalConstraintConfig(
        allowed_actions=["read"],
    ),
)

try:
    RoleEnvelope.validate_tightening(
        parent_envelope=cto_envelope,
        child_envelope=wider_envelope,
    )
    assert False, "Should raise MonotonicTighteningError"
except MonotonicTighteningError:
    pass  # Expected: child max_spend exceeds parent

# ── 6. TaskEnvelope — ephemeral narrowing for a task ─────────────────

task_env = TaskEnvelope(
    id="te-deploy-v2",
    task_id="task-deploy-v2",
    parent_envelope_id="re-backend-lead",
    envelope=ConstraintEnvelopeConfig(
        id="env-deploy-task",
        confidentiality_clearance=ConfidentialityLevel.RESTRICTED,
        financial=FinancialConstraintConfig(
            max_spend_usd=500.0,  # Much tighter for this specific task
        ),
        operational=OperationalConstraintConfig(
            allowed_actions=["read", "deploy"],
        ),
        data_access=DataAccessConstraintConfig(
            read_paths=["/engineering"],
            write_paths=["/engineering"],
        ),
    ),
    expires_at=datetime.now(UTC) + timedelta(hours=4),
)

assert task_env.task_id == "task-deploy-v2"
assert task_env.is_expired is False

# Expired task envelope
expired_task = TaskEnvelope(
    id="te-old",
    task_id="task-old",
    parent_envelope_id="re-backend-lead",
    envelope=ConstraintEnvelopeConfig(
        id="env-old-task",
        operational=OperationalConstraintConfig(allowed_actions=["read"]),
    ),
    expires_at=datetime.now(UTC) - timedelta(hours=1),  # Already expired
)

assert expired_task.is_expired is True

# ── 7. compute_effective_envelope — three-layer model ────────────────
# Effective = intersection of all ancestor RoleEnvelopes + TaskEnvelope.
#
# RoleEnvelope (standing)
#   intersection (monotonic tightening)
# TaskEnvelope (ephemeral)
#   =
# EffectiveEnvelope (computed)

# Create supervisor envelope
supervisor_role_env = RoleEnvelope(
    id="re-cto",
    defining_role_address="R1",  # Board defines CTO envelope
    target_role_address="D1-R1",
    envelope=cto_envelope,
)

# Create direct report envelope
report_role_env = RoleEnvelope(
    id="re-lead",
    defining_role_address="D1-R1",  # CTO defines lead envelope
    target_role_address="D1-R1-T1-R1",
    envelope=lead_envelope,
)

# Map envelopes by target_role_address
role_envelopes = {
    "D1-R1": supervisor_role_env,
    "D1-R1-T1-R1": report_role_env,
}

# Compute effective envelope for the Backend Lead
effective = compute_effective_envelope(
    role_address="D1-R1-T1-R1",
    role_envelopes=role_envelopes,
    task_envelope=None,
)

assert effective is not None
# The effective envelope is the intersection of CTO + Lead envelopes
assert effective.financial is not None
assert effective.financial.max_spend_usd == 5000.0  # min(50000, 5000)

# ── 8. Effective envelope with task envelope ─────────────────────────

effective_with_task = compute_effective_envelope(
    role_address="D1-R1-T1-R1",
    role_envelopes=role_envelopes,
    task_envelope=task_env,
)

assert effective_with_task is not None
assert effective_with_task.financial is not None
assert effective_with_task.financial.max_spend_usd == 500.0  # min(5000, 500)

# The task repeats the role's path, so the limit stays in place.
# Section 13 shows what goes wrong when the paths differ.
assert effective_with_task.data_access.read_paths == ["/engineering"]
assert effective_with_task.data_access.write_paths == ["/engineering"]

# ── 9. Expired task envelopes are ignored ────────────────────────────

effective_expired_task = compute_effective_envelope(
    role_address="D1-R1-T1-R1",
    role_envelopes=role_envelopes,
    task_envelope=expired_task,
)

assert effective_expired_task is not None
# Expired task is skipped, so result equals role-only effective
assert effective_expired_task.financial is not None
assert effective_expired_task.financial.max_spend_usd == 5000.0

# ── 10. No envelopes means maximally permissive ─────────────────────

no_envelope = compute_effective_envelope(
    role_address="D1-R1",
    role_envelopes={},
    task_envelope=None,
)
assert no_envelope is None  # None = no constraints (maximally permissive)

# ── 11. NaN/Inf validation — security invariant ─────────────────────
# NaN bypasses all numeric comparisons. Inf bypasses budget checks.
# The SDK rejects both explicitly.

try:
    FinancialConstraintConfig(
        max_spend_usd=float("nan"),
    )
    assert False, "Should reject NaN"
except ValueError:
    pass  # Expected: NaN values bypass governance checks

try:
    FinancialConstraintConfig(
        max_spend_usd=float("inf"),
    )
    assert False, "Should reject Inf"
except ValueError:
    pass  # Expected: Inf values bypass governance checks

# ── 12. Dimension scope for intersections ────────────────────────────
# When dimension_scope is provided, only those dimensions are intersected
# from the second envelope. Others are taken from the first unchanged.

base = ConstraintEnvelopeConfig(
    id="env-base",
    financial=FinancialConstraintConfig(max_spend_usd=10000.0),
    operational=OperationalConstraintConfig(
        allowed_actions=["read", "write", "deploy"],
    ),
)

override = ConstraintEnvelopeConfig(
    id="env-override",
    financial=FinancialConstraintConfig(max_spend_usd=1000.0),
    operational=OperationalConstraintConfig(
        allowed_actions=["read"],
    ),
)

# Only intersect financial, keep operational from base
scoped = intersect_envelopes(
    base,
    override,
    dimension_scope=frozenset({"financial"}),
)

assert scoped.financial is not None
assert scoped.financial.max_spend_usd == 1000.0  # Intersected
# Operational is preserved from base (not intersected)
assert "deploy" in scoped.operational.allowed_actions

# ── 13. Paths: an empty list means NO LIMIT ─────────────────────────
# GovernanceEngine checks read_paths and write_paths. Three rules:
#
#   1. Write a plain folder, such as "/engineering". It covers every file
#      inside. "*" and "**" have no special meaning.
#   2. An EMPTY list does not mean "nothing allowed". The engine then skips
#      the check, so there is no limit. It also skips the check when your
#      request does not name a path.
#   3. Layers are compared as exact text. "/engineering" and
#      "/engineering/backend" have nothing in common, so their intersection
#      is empty, and rule 2 applies.
#
# So a child envelope can lose a limit that its parent has. Check for this
# before you ask the engine, as checked_level() does below.


def path_envelope(paths: list[str]) -> ConstraintEnvelopeConfig:
    """An envelope with the same read and write paths."""
    return ConstraintEnvelopeConfig(
        id="env-paths",
        operational=OperationalConstraintConfig(allowed_actions=["read", "write"]),
        data_access=DataAccessConstraintConfig(read_paths=paths, write_paths=paths),
    )


def engine_with(envelope: ConstraintEnvelopeConfig) -> GovernanceEngine:
    """An engine with one role, D1-R1, that has this envelope."""
    engine = GovernanceEngine(
        OrgDefinition(
            org_id="path-demo",
            name="Path Demo",
            departments=[DepartmentConfig(department_id="eng", name="Engineering")],
            roles=[
                RoleDefinition(role_id="cto", name="CTO", is_primary_for_unit="eng")
            ],
        )
    )
    engine.set_role_envelope(
        RoleEnvelope(
            id="re-paths",
            defining_role_address="R1",
            target_role_address="D1-R1",
            envelope=envelope,
        )
    )
    return engine


def checked_level(
    engine: GovernanceEngine, access: str, path: str, task_id: str | None = None
) -> str:
    """Check the request and the limits first. Then ask the engine."""
    if access not in ("read", "write") or not path:
        raise ValueError("Say whether you read or write, and which path")
    envelope = engine.compute_envelope("D1-R1", task_id=task_id)
    data = envelope.data_access if envelope is not None else None
    if data is None or not data.read_paths or not data.write_paths:
        raise ValueError("This envelope has no path limit. Set its paths first")
    context = {"resource_path": path, "access_type": access}
    if task_id is not None:
        context["task_id"] = task_id
    return engine.verify_action("D1-R1", access, context).level


OWN_FILE = "/engineering/backend/app.py"
OTHER_FILE = "/finance/salaries.csv"

plain = engine_with(path_envelope(["/engineering"]))
stars = engine_with(path_envelope(["/engineering/**"]))

for access in ("read", "write"):
    # Rule 1: a plain folder covers its files, and nothing else.
    assert checked_level(plain, access, OWN_FILE) == "auto_approved"
    assert checked_level(plain, access, OTHER_FILE) == "blocked"
    # With "**" the role cannot even reach its own files.
    assert checked_level(stars, access, OWN_FILE) == "blocked"

# Two different folders have no text in common, so the result is empty
no_overlap = intersect_envelopes(
    path_envelope(["/engineering"]), path_envelope(["/engineering/backend"])
)
assert no_overlap.data_access.read_paths == []
assert no_overlap.data_access.write_paths == []

# This task envelope forgot its paths
plain.set_task_envelope(
    TaskEnvelope(
        id="te-no-paths",
        task_id="task-no-paths",
        parent_envelope_id="re-paths",
        envelope=ConstraintEnvelopeConfig(
            id="env-no-paths",
            operational=OperationalConstraintConfig(allowed_actions=["read", "write"]),
        ),
        expires_at=datetime.now(UTC) + timedelta(hours=1),
    )
)

# Our check refuses both, so no file is opened by mistake
for bad_engine, task_id in [
    (engine_with(no_overlap), None),
    (plain, "task-no-paths"),
]:
    try:
        checked_level(bad_engine, "read", OWN_FILE, task_id=task_id)
    except ValueError as e:
        assert "no path limit" in str(e)
    else:
        raise AssertionError("An envelope without a path limit was accepted")

# To avoid the problem, repeat the same paths in every envelope.

# ── 14. What an empty field means in the other dimensions ───────────
# allowed_actions is the safe one: an empty list means nothing is allowed.
# For paths, channels, money and hours, an empty or missing field means no
# limit. The engine also checks only the facts that you pass to it, and it
# keeps no totals: max_spend_usd limits each action, not the sum.
#
# So check two things before you ask: the envelope has every limit, and the
# request has every fact.

# Every limit is set here
LIMITS = {
    "operational": OperationalConstraintConfig(allowed_actions=["send"]),
    "financial": FinancialConstraintConfig(max_spend_usd=100.0),
    "communication": CommunicationConstraintConfig(allowed_channels=["chat"]),
    "temporal": TemporalConstraintConfig(
        active_hours_start="00:00", active_hours_end="23:59"
    ),
}


def ask(context: dict, **changes) -> str:
    """Check the envelope and the request first. Then ask to "send"."""
    envelope = ConstraintEnvelopeConfig(id="env-send", **{**LIMITS, **changes})
    channels = envelope.communication and envelope.communication.allowed_channels
    hours = envelope.temporal
    if envelope.financial is None:
        raise ValueError("Set a spending limit first")
    if not channels:
        raise ValueError("List the allowed channels first")
    if not (hours and hours.active_hours_start and hours.active_hours_end):
        raise ValueError("Set both the start and the end of the active hours first")
    for fact in ("channel", "is_external", "cost"):
        if context.get(fact) is None:
            raise ValueError(f"The request must say its {fact}")
    return engine_with(envelope).verify_action("D1-R1", "send", context).level


# A complete request inside every limit is approved
chat = {"channel": "chat", "is_external": False, "cost": 1.0}
assert ask(chat) == "auto_approved"

# The engine stops a request that breaks one limit
assert ask({**chat, "channel": "email"}) == "blocked"
assert ask({**chat, "cost": 500.0}) == "blocked"
no_actions = OperationalConstraintConfig(allowed_actions=[])
assert ask(chat, operational=no_actions) == "blocked"

now = datetime.now(UTC)
start = (now + timedelta(hours=2)).strftime("%H:%M")
end = (now + timedelta(hours=3)).strftime("%H:%M")
later = TemporalConstraintConfig(active_hours_start=start, active_hours_end=end)
assert ask(chat, temporal=later) == "blocked"

# External messages need a person's approval by default. "held" means the
# action waits for that approval.
assert ask({**chat, "is_external": True}) == "held"

# Our check refuses an envelope with an empty limit
for empty in (
    {"financial": None},
    {"communication": CommunicationConstraintConfig(allowed_channels=[])},
    {"temporal": TemporalConstraintConfig(active_hours_start=start)},
):
    try:
        ask(chat, **empty)
    except ValueError:
        pass  # Expected: fill in the limit first
    else:
        raise AssertionError(f"An empty limit was accepted: {empty}")

# It also refuses a request that leaves out a fact
for fact in chat:
    incomplete = {key: value for key, value in chat.items() if key != fact}
    try:
        ask(incomplete)
    except ValueError as e:
        assert fact in str(e)
    else:
        raise AssertionError(f"A request without its {fact} was accepted")

print("PASS: 06-pact/04_envelopes")
