# Chapter 4: Operating Envelopes

## Overview

Clearance controls _what data_ a role can see. Operating envelopes control _what a role can do_ -- spending limits, allowed actions, data paths, and time windows. Envelopes follow one rule: **monotonic tightening**. A child envelope should never allow more than its parent. In this version the SDK does not enforce the rule everywhere, so this chapter also shows the checks to add yourself. This chapter teaches you how to create, intersect, and compute effective envelopes.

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

A manager cannot grant their subordinate more authority than they themselves have. This is monotonic tightening: each layer down the hierarchy should only narrow the envelope, never widen it. The aim is that nobody can gain extra authority through delegation.

> **Known gaps:** in this version the SDK does not keep the rule by itself.
>
> - An empty limit is usually not checked at all.
> - `validate_tightening()` does not compare the action limits per hour and per day.
> - Two time windows that do not overlap can combine into a window that is wider than both.
>
> So Step 4 builds one small helper, `check_delegation()`. Use it on every child envelope, before you give the envelope to the engine.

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

> **Security warning:** an empty `read_paths` or `write_paths` list means **no limit**, not "nothing allowed". The paths `/engineering` and `/engineering/backend` are different texts, so their intersection is empty, and the engine then allows every path. Repeat the same paths in every envelope. Step 8 adds a check for this.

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
| `intersect_envelopes(a, b)`                       | Combine two envelopes, field by field            |
| `compute_effective_envelope(...)`                 | Three-layer intersection                         |
| `RoleEnvelope.validate_tightening(parent, child)` | Compare most limits. Not enough alone (Step 4)   |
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
else:
    raise AssertionError("The wider envelope was accepted")
```

`validate_tightening()` misses some cases, so add the missing checks around it. This helper is stricter than the SDK. It accepts only hours within one day, in one timezone:

```python
from kailash.trust.pact.config import TemporalConstraintConfig

def check_delegation(parent, child):
    """Raise an error unless the child stays inside its parent."""
    RoleEnvelope.validate_tightening(parent_envelope=parent, child_envelope=child)

    # validate_tightening() does not compare the two action limits
    for name in ("max_actions_per_hour", "max_actions_per_day"):
        most = getattr(parent.operational, name)
        asked = getattr(child.operational, name)
        if most is not None and (asked is None or asked > most):
            raise ValueError(f"{name} must not be above {most}")

    # An empty list means "no limit", so the child must not drop one
    for part, name in [
        ("data_access", "read_paths"),
        ("data_access", "write_paths"),
        ("communication", "allowed_channels"),
    ]:
        if getattr(getattr(parent, part), name) and not getattr(
            getattr(child, part), name
        ):
            raise ValueError(f"The child has no {name}")

    # Accept only working hours that start and end on the same day
    for hours in (parent.temporal, child.temporal):
        start, end = hours.active_hours_start, hours.active_hours_end
        if (start or end) and not (start and end and start < end):
            raise ValueError("Active hours need a start before their end")
    if parent.temporal.timezone != child.temporal.timezone:
        raise ValueError("Use the same timezone in both envelopes")


def office(actions_per_hour, start, end):
    """An envelope with an action limit and working hours."""
    return ConstraintEnvelopeConfig(
        id="env-office",
        operational=OperationalConstraintConfig(
            allowed_actions=["read"], max_actions_per_hour=actions_per_hour
        ),
        temporal=TemporalConstraintConfig(
            active_hours_start=start, active_hours_end=end
        ),
    )


check_delegation(cto_envelope, lead_envelope)
check_delegation(office(10, "09:00", "17:00"), office(5, "10:00", "12:00"))

for unsafe in (
    office(20, "10:00", "12:00"),  # More actions than the parent
    office(5, "18:00", "20:00"),  # Hours that do not overlap
    office(5, "16:00", "10:00"),  # Hours that run past midnight
):
    try:
        check_delegation(office(10, "09:00", "17:00"), unsafe)
    except (MonotonicTighteningError, ValueError):
        pass  # Expected: refused
    else:
        raise AssertionError("An unsafe envelope was accepted")
```

With several layers, check each child against the envelope directly above it. A task envelope is a child too: check it against the role's effective envelope.

### Step 5: Task Envelopes

Task envelopes are ephemeral. They are meant to narrow the standing envelope for one task, and they expire automatically:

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
else:
    raise AssertionError("NaN was accepted")

try:
    FinancialConstraintConfig(max_spend_usd=float("inf"))
except ValueError:
    pass  # Inf bypasses budget checks
else:
    raise AssertionError("Inf was accepted")
```

### Step 8: Write Paths Safely

`GovernanceEngine` checks the paths. Write a plain folder: `/engineering` covers every file inside it. The characters `*` and `**` have no special meaning.

The engine skips the path check when the list is empty, or when your request does not name a path. So `checked_level()` below refuses both cases before it asks the engine:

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

def checked_level(engine, access, path, task_id=None):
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
    # A plain folder covers its files, and nothing else
    assert checked_level(plain, access, OWN_FILE) == "auto_approved"
    assert checked_level(plain, access, OTHER_FILE) == "blocked"

    # With "**" the role cannot even reach its own files
    assert checked_level(stars, access, OWN_FILE) == "blocked"
```

Two envelopes with different folders, or a child that leaves out its paths, would lose the limit without an error. Both helpers refuse this:

```python
# A child with no paths, or with a different path text, is refused
for paths in ([], ["/engineering/backend"]):
    try:
        check_delegation(path_envelope(["/engineering"]), path_envelope(paths))
    except (MonotonicTighteningError, ValueError):
        pass  # Expected: refused
    else:
        raise AssertionError("An envelope that loses its paths was accepted")

# checked_level() also refuses an envelope without paths
try:
    checked_level(engine_with(path_envelope([])), "read", OWN_FILE)
except ValueError as e:
    assert "no path limit" in str(e)
else:
    raise AssertionError("An envelope without a path limit was accepted")
```

### Step 9: Know What an Empty Field Means

`allowed_actions` is the safe one: an empty list means nothing is allowed. For most other fields, empty or left out means **no limit**, so always fill them in. The last row is an exception:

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

The engine also checks only the facts that you pass to it. It cannot check a cost or a channel that your request leaves out. And it keeps no totals: `max_spend_usd` limits each action, not the sum of all actions, and the action limits need the count from you.

So check two things before you ask: the envelope has every limit, and the request has every fact.

> **Go ahead only when the level is `auto_approved`.** The engine stops at the first limit that needs attention. So `flagged` and `held` do not mean that the other limits were checked. Note that `verdict.allowed` is also `True` for `flagged`, so it is not enough.

```python
from kailash.trust.pact.config import CommunicationConstraintConfig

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
    """Check the envelope and the request first. Then ask to "send".

    Go ahead only when the answer is "auto_approved".
    """
    envelope = ConstraintEnvelopeConfig(id="env-send", **{**LIMITS, **changes})
    channels = envelope.communication and envelope.communication.allowed_channels
    hours = envelope.temporal
    if envelope.financial is None:
        raise ValueError("Set a spending limit first")
    if not channels:
        raise ValueError("List the allowed channels first")
    start = hours.active_hours_start if hours else None
    end = hours.active_hours_end if hours else None
    if not (start and end and start < end):
        raise ValueError("Active hours need a start before their end")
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

# One minute at the other end of the day, so it is never the time now
morning = datetime.now(UTC).hour < 12
closed = TemporalConstraintConfig(
    active_hours_start="23:58" if morning else "00:00",
    active_hours_end="23:59" if morning else "00:01",
)
assert ask(chat, temporal=closed) == "blocked"

# External messages need a person's approval by default. "held" means the
# action waits for that approval.
assert ask({**chat, "is_external": True}) == "held"

# A cost near the limit is "flagged". The engine stops checking there, so
# this answer does not say that the other limits are met. Do not go ahead.
assert ask({**chat, "cost": 90.0}) == "flagged"

# Our check refuses an envelope with an empty limit
for empty in (
    {"financial": None},
    {"communication": CommunicationConstraintConfig(allowed_channels=[])},
    {"temporal": TemporalConstraintConfig(active_hours_start="09:00")},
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
```

Write a check like this for every kind of action in your own system. Include each fact that a limit needs, such as the path, the channel, the data type and the cost.

## Common Mistakes

1. **Widening instead of tightening** -- Attempting to give a subordinate more permissive limits than the supervisor. Check every child with a helper such as `check_delegation()`.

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
- Monotonic tightening is the rule for delegation. The SDK does not enforce it fully, so check each child envelope yourself
- Intersection takes the minimum of numbers and the common entries of lists. An empty path list then means no limit
- Task envelopes provide ephemeral narrowing that expires automatically
- Go ahead only on `auto_approved`. A `flagged` answer does not mean that every limit was checked
- NaN and Inf are explicitly rejected as security invariants
- An empty path list means no path limit, so repeat the paths in every envelope
- Only an empty `allowed_actions` list means "nothing allowed"

## Next Chapter

[Chapter 5: 5-Step Access Enforcement](05_access.md) -- The complete algorithm that combines clearance, posture, compartments, containment, and cross-boundary paths into a single access decision.
