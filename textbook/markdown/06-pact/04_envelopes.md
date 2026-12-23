# Chapter 4: Operating Envelopes

## Overview

Clearance controls _what data_ a role can see. Operating envelopes control _what a role can do_ -- spending limits, allowed actions, data paths, and time windows. Envelopes follow a strict rule: **monotonic tightening**. A child envelope can never be more permissive than its parent. This chapter teaches you how to create, intersect, and compute effective envelopes.

## Prerequisites

- [Chapter 3: Knowledge Clearance](03_clearance.md)
- Understanding of set intersection operations

## Concepts

### What are Operating Envelopes?

An operating envelope is a multi-dimensional boundary that constrains what a role can do. It covers:

- **Financial** -- spending limits, API cost budgets, approval thresholds
- **Operational** -- allowed/blocked actions
- **Data access** -- read/write path patterns
- **Confidentiality** -- classification ceiling

### Why Monotonic Tightening?

A manager cannot grant their subordinate more authority than they themselves have. This is monotonic tightening: each layer down the hierarchy can only narrow the envelope, never widen it. This prevents privilege escalation through delegation.

### Three Envelope Layers

| Layer             | Type      | Lifetime                | Purpose                                     |
| ----------------- | --------- | ----------------------- | ------------------------------------------- |
| RoleEnvelope      | Standing  | Permanent until changed | Supervisor defines subordinate's boundaries |
| TaskEnvelope      | Ephemeral | Expires after task      | Narrow the envelope for a specific task     |
| EffectiveEnvelope | Computed  | Per-request             | Intersection of all layers                  |

### How Intersection Works

When two envelopes are intersected:

- **Financial**: minimum of numeric limits
- **Operational**: intersection of allowed actions, union of blocked actions
- **Data access**: paths that appear in both lists, compared as exact text

> **Security warning:** an empty `read_paths` or `write_paths` list means **no limit**, not "nothing allowed". The paths `/engineering` and `/engineering/backend` are different texts, so their intersection is empty, and the engine then allows every path. Repeat the same paths in every envelope. Step 8 shows this.

- **Confidentiality**: minimum of levels

## Key API

| Class / Function                                  | Purpose                                          |
| ------------------------------------------------- | ------------------------------------------------ |
| `ConstraintEnvelopeConfig`                        | Multi-dimensional constraint specification       |
| `FinancialConstraintConfig`                       | Spending limits and approval thresholds          |
| `OperationalConstraintConfig`                     | Allowed and blocked action lists                 |
| `DataAccessConstraintConfig`                      | Read and write path patterns                     |
| `RoleEnvelope`                                    | Standing envelope from supervisor to subordinate |
| `TaskEnvelope`                                    | Ephemeral narrowing for a specific task          |
| `intersect_envelopes(a, b)`                       | Compute most restrictive combination             |
| `compute_effective_envelope(...)`                 | Three-layer intersection                         |
| `RoleEnvelope.validate_tightening(parent, child)` | Verify monotonic tightening                      |
| `MonotonicTighteningError`                        | Raised when child exceeds parent                 |

## Code Walkthrough

### Step 1: Create an Envelope

```python
from kailash.trust import ConfidentialityLevel
from kailash.trust.pact.config import (
    ConstraintEnvelopeConfig, FinancialConstraintConfig,
    OperationalConstraintConfig, DataAccessConstraintConfig,
)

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
```

### Step 2: Create a Tighter Subordinate Envelope

```python
lead_envelope = ConstraintEnvelopeConfig(
    id="env-lead",
    confidentiality_clearance=ConfidentialityLevel.CONFIDENTIAL,
    financial=FinancialConstraintConfig(
        max_spend_usd=5000.0,
        api_cost_budget_usd=1000.0,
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
```

### Step 3: Intersect Envelopes

```python
from kailash.trust.pact import intersect_envelopes

intersection = intersect_envelopes(cto_envelope, lead_envelope)

# Financial: min of limits
assert intersection.financial.max_spend_usd == 5000.0     # min(50000, 5000)
assert intersection.financial.api_cost_budget_usd == 1000.0  # min(5000, 1000)

# Operational: intersection of allowed, union of blocked
assert "deploy" in intersection.operational.allowed_actions
assert "approve" not in intersection.operational.allowed_actions  # blocked by lead
assert "approve" in intersection.operational.blocked_actions

# Data access: intersection of paths
assert "/engineering" in intersection.data_access.read_paths
assert "/shared" not in intersection.data_access.read_paths  # only in CTO

# Confidentiality: min of levels
assert intersection.confidentiality_clearance == ConfidentialityLevel.CONFIDENTIAL
```

### Step 4: Validate Monotonic Tightening

```python
from kailash.trust.pact import MonotonicTighteningError, RoleEnvelope

# This passes: lead is tighter than CTO
RoleEnvelope.validate_tightening(parent_envelope=cto_envelope, child_envelope=lead_envelope)

# This fails: child has higher spend than parent
try:
    wider = ConstraintEnvelopeConfig(
        id="too-wide",
        financial=FinancialConstraintConfig(max_spend_usd=100000.0),
        operational=OperationalConstraintConfig(allowed_actions=["read"]),
    )
    RoleEnvelope.validate_tightening(parent_envelope=cto_envelope, child_envelope=wider)
except MonotonicTighteningError:
    pass  # Child max_spend exceeds parent
```

### Step 5: Task Envelopes

Task envelopes are ephemeral -- they narrow the standing envelope for a specific task and expire automatically:

```python
from datetime import UTC, datetime, timedelta
from kailash.trust.pact import TaskEnvelope

task_env = TaskEnvelope(
    id="te-deploy-v2",
    task_id="task-deploy-v2",
    parent_envelope_id="re-backend-lead",
    envelope=ConstraintEnvelopeConfig(
        id="env-deploy-task",
        financial=FinancialConstraintConfig(max_spend_usd=500.0),
        operational=OperationalConstraintConfig(allowed_actions=["read", "deploy"]),
        # Repeat the role's paths. Leaving them out would remove the limit.
        data_access=DataAccessConstraintConfig(
            read_paths=["/engineering"],
            write_paths=["/engineering"],
        ),
    ),
    expires_at=datetime.now(UTC) + timedelta(hours=4),
)

assert task_env.is_expired is False
```

### Step 6: Compute Effective Envelope

The effective envelope is the intersection of all ancestor RoleEnvelopes plus any TaskEnvelope:

```python
from kailash.trust.pact import compute_effective_envelope

# Envelopes are stored by the address of the role they apply to
role_envelopes = {
    "D1-R1": RoleEnvelope(
        id="re-cto", defining_role_address="R1",
        target_role_address="D1-R1", envelope=cto_envelope,
    ),
    "D1-R1-T1-R1": RoleEnvelope(
        id="re-lead", defining_role_address="D1-R1",
        target_role_address="D1-R1-T1-R1", envelope=lead_envelope,
    ),
}

effective = compute_effective_envelope(
    role_address="D1-R1-T1-R1",
    role_envelopes=role_envelopes,
    task_envelope=task_env,
)
assert effective.financial.max_spend_usd == 500.0  # min(5000, 500)
assert effective.data_access.read_paths == ["/engineering"]
assert effective.data_access.write_paths == ["/engineering"]
```

Expired task envelopes are ignored. No envelopes means maximally permissive (returns `None`).

### Step 7: Security Invariants

The SDK rejects NaN and Inf values that would bypass numeric comparisons:

```python
try:
    FinancialConstraintConfig(max_spend_usd=float("nan"))
except ValueError:
    pass  # NaN bypasses all comparisons

try:
    FinancialConstraintConfig(max_spend_usd=float("inf"))
except ValueError:
    pass  # Inf bypasses budget checks
```

### Step 8: Write Paths Safely

`GovernanceEngine` enforces the paths. Write a plain folder: `/engineering` covers every file inside it. The characters `*` and `**` have no special meaning.

```python
from kailash.trust.pact import GovernanceEngine, RoleDefinition
from kailash.trust.pact.config import DepartmentConfig, OrgDefinition

def path_envelope(paths):
    """An envelope with the same read and write paths."""
    return ConstraintEnvelopeConfig(
        id="env-paths",
        operational=OperationalConstraintConfig(allowed_actions=["read", "write"]),
        data_access=DataAccessConstraintConfig(read_paths=paths, write_paths=paths),
    )

def engine_with(envelope):
    """An engine with one role, D1-R1, that has this envelope."""
    engine = GovernanceEngine(OrgDefinition(
        org_id="path-demo", name="Path Demo",
        departments=[DepartmentConfig(department_id="eng", name="Engineering")],
        roles=[RoleDefinition(role_id="cto", name="CTO", is_primary_for_unit="eng")],
    ))
    engine.set_role_envelope(RoleEnvelope(
        id="re-paths", defining_role_address="R1",
        target_role_address="D1-R1", envelope=envelope,
    ))
    return engine

def level(engine, access, path, **extra):
    """Ask the engine whether D1-R1 may read or write this path."""
    context = {"resource_path": path, "access_type": access, **extra}
    return engine.verify_action("D1-R1", access, context).level

plain = engine_with(path_envelope(["/engineering"]))
stars = engine_with(path_envelope(["/engineering/**"]))
no_overlap = engine_with(intersect_envelopes(
    path_envelope(["/engineering"]), path_envelope(["/engineering/backend"]),
))

for access in ("read", "write"):
    # A plain folder covers its files, and nothing else
    assert level(plain, access, "/engineering/backend/app.py") == "auto_approved"
    assert level(plain, access, "/finance/salaries.csv") == "blocked"

    # With "**" the role cannot even reach its own files
    assert level(stars, access, "/engineering/backend/app.py") == "blocked"

    # Danger: the intersection is empty, so every path is allowed
    assert level(no_overlap, access, "/finance/salaries.csv") == "auto_approved"
```

A task envelope that leaves out its paths has the same effect. The engine accepts it, and the role loses its path limit during that task:

```python
plain.set_task_envelope(TaskEnvelope(
    id="te-no-paths", task_id="task-no-paths", parent_envelope_id="re-paths",
    envelope=ConstraintEnvelopeConfig(
        id="env-no-paths",
        operational=OperationalConstraintConfig(allowed_actions=["read", "write"]),
    ),
    expires_at=datetime.now(UTC) + timedelta(hours=1),
))

for access in ("read", "write"):
    assert level(plain, access, "/finance/salaries.csv",
                 task_id="task-no-paths") == "auto_approved"
```

### Step 9: Know What an Empty Field Means

`allowed_actions` is the safe one: an empty list means nothing is allowed. For most other fields, empty or left out means **no limit**. The last row is an exception:

| Field                                         | Empty or left out means                        |
| --------------------------------------------- | ---------------------------------------------- |
| `allowed_actions`                             | Nothing is allowed                             |
| `read_paths`, `write_paths`                   | Every path is allowed                          |
| `blocked_data_types`                          | No data type is blocked                        |
| `allowed_channels`                            | Every channel is allowed                       |
| `financial`                                   | Any cost is allowed                            |
| `active_hours_start` or `active_hours_end`    | Any time is allowed                            |
| `max_actions_per_day`, `max_actions_per_hour` | Any number of actions                          |
| No envelope at all                            | Every action is allowed                        |
| `external_requires_approval`                  | External messages wait for a person's approval |

```python
from kailash.trust.pact.config import (
    CommunicationConstraintConfig, TemporalConstraintConfig,
)

def ask(context: dict, **dimensions) -> str:
    """Ask for the action "send" under an envelope with these dimensions."""
    limits = {
        "operational": OperationalConstraintConfig(allowed_actions=["send"]),
        **dimensions,
    }
    engine = engine_with(ConstraintEnvelopeConfig(id="env-empty", **limits))
    return engine.verify_action("D1-R1", "send", context).level


# Actions: an empty list blocks everything
no_actions = OperationalConstraintConfig(allowed_actions=[])
assert ask({}, operational=no_actions) == "blocked"

# Channels: an empty list allows every channel
mail = {"channel": "email"}
only_chat = CommunicationConstraintConfig(allowed_channels=["chat"])
no_channels = CommunicationConstraintConfig(allowed_channels=[])
assert ask(mail, communication=only_chat) == "blocked"
assert ask(mail, communication=no_channels) == "auto_approved"

# One limit stays on: external messages need a person's approval by
# default. "held" means the action waits for that approval.
external_mail = {"channel": "email", "is_external": True}
assert ask(external_mail, communication=no_channels) == "held"
assert ask(external_mail) == "held"  # Even with no communication part

# Money: without a financial part, any cost is allowed
cost = {"cost": 1_000_000.0}
small_budget = FinancialConstraintConfig(max_spend_usd=100.0)
assert ask(cost, financial=small_budget) == "blocked"
assert ask(cost, financial=None) == "auto_approved"

# Hours: you need both a start and an end. One alone sets no limit.
now = datetime.now(UTC)
start = (now + timedelta(hours=2)).strftime("%H:%M")
end = (now + timedelta(hours=3)).strftime("%H:%M")
later = TemporalConstraintConfig(active_hours_start=start, active_hours_end=end)
no_end = TemporalConstraintConfig(active_hours_start=start)
assert ask({}, temporal=later) == "blocked"
assert ask({}, temporal=no_end) == "auto_approved"

# The engine can only check what you tell it. Leave out the channel, and
# the channel limit is not checked.
assert ask({}, communication=only_chat) == "auto_approved"
```

The last check matters: the engine only checks what your code passes in the context. Always pass the path, channel, data type and cost of the action.

## Common Mistakes

1. **Widening instead of tightening** -- Attempting to give a subordinate more permissive limits than the supervisor. Always validate with `RoleEnvelope.validate_tightening()`.

2. **Forgetting task expiry** -- Task envelopes expire silently. After expiry, the effective envelope reverts to the standing RoleEnvelope.

3. **Ignoring the intersection semantics** -- An action blocked in ANY layer is blocked in the intersection. An action must be allowed in ALL layers to be effective.

4. **Reading an empty path list as "no access"** -- It means no limit. Repeat the same paths in every envelope, and check that the effective lists are not empty.

5. **Leaving out the context** -- The engine cannot check a path, channel or cost that you do not pass to `verify_action()`.

## Exercises

1. **Three-Layer Stack**: Create a VP envelope, a Manager envelope, and a Developer envelope. Verify that each layer tightens monotonically.

2. **Task Scoping**: Create a task envelope that restricts a developer to only `["read"]` actions for 2 hours. Compute the effective envelope and verify.

3. **Dimension Scope**: Use the `dimension_scope` parameter of `intersect_envelopes()` to intersect only the financial dimension while preserving other dimensions unchanged.

## Key Takeaways

- Operating envelopes constrain what a role can do across financial, operational, and data dimensions
- Monotonic tightening prevents privilege escalation through delegation
- Intersection computes the most restrictive combination: min for numbers, intersection for sets
- Task envelopes provide ephemeral narrowing that expires automatically
- NaN and Inf are explicitly rejected as security invariants
- An empty path list means no path limit, so repeat the paths in every envelope
- Only an empty `allowed_actions` list means "nothing allowed"

## Next Chapter

[Chapter 5: 5-Step Access Enforcement](05_access.md) -- The complete algorithm that combines clearance, posture, compartments, containment, and cross-boundary paths into a single access decision.
