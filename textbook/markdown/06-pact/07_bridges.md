# Chapter 7: Cross-Functional Bridges

## Overview

KSPs share at the unit level -- every role in the target unit gets access. Sometimes you need surgical precision: one specific role accessing another specific role's data. **PactBridge** provides role-to-role access paths across organizational boundaries. This chapter teaches you how to create, configure, and use bridges for standing, scoped, and ad-hoc cross-functional access.

## Prerequisites

- [Chapter 6: Knowledge Items & Share Policies](06_knowledge.md)

## Concepts

### What is a Bridge?

A `PactBridge` grants one role access to another role's domain. Unlike KSPs (unit-level), bridges are role-level: they connect two specific positions in the org chart. Bridges do not cascade to subordinates.

### Three Bridge Types

| Type       | Meant For             | Fields to Set                       |
| ---------- | --------------------- | ----------------------------------- |
| `standing` | Ongoing collaboration | `max_classification`                |
| `scoped`   | Named operations      | `operational_scope`, `shared_paths` |
| `ad_hoc`   | One-off collaboration | `expires_at`                        |

`bridge_type` is only a label. The limits come from the other fields. A bridge labelled `ad_hoc` never expires unless you set `expires_at`.

`operational_scope` records which operations the bridge is for. `can_access()` does not check it, because it does not know the current operation. To limit what a bridge opens, set `shared_paths`.

> **Security warning:** an optional field that you leave out sets no limit.
>
> - Empty `shared_paths`: any path, even on a `scoped` bridge.
> - `expires_at=None`: the bridge never expires.
> - Empty `operational_scope`: the bridge is not tied to any operation.

### Bilateral vs Unilateral

- **Bilateral** (`bilateral=True`): Both roles can access each other's data
- **Unilateral** (`bilateral=False`): Only role_a can access role_b's data; not the reverse

### When to Use Bridges vs KSPs

- **Bridge**: Backend Lead needs to see SOC Lead's incident reports (role-to-role)
- **KSP**: All of Engineering needs access to Finance's quarterly reports (unit-to-unit)

KSPs are checked before bridges. If a KSP covers a request but refuses it, a bridge cannot allow it (see Chapter 6).

## Key API

| Class / Function  | Purpose                                                                    |
| ----------------- | -------------------------------------------------------------------------- |
| `PactBridge`      | Frozen dataclass: role_a, role_b, type, classification cap, bilateral flag |
| `can_access(...)` | Evaluates bridges at Step 4e                                               |

## Code Walkthrough

### Setup: An Org with Two Departments

```python
from kailash.trust import ConfidentialityLevel
from kailash.trust.pact import (
    RoleClearance, RoleDefinition, VettingStatus, compile_org,
)
from kailash.trust.pact.config import DepartmentConfig, OrgDefinition, TeamConfig

compiled = compile_org(OrgDefinition(
    org_id="bridge-demo", name="Bridge Demo Corp",
    departments=[
        DepartmentConfig(department_id="engineering", name="Engineering"),
        DepartmentConfig(department_id="security", name="Security"),
    ],
    teams=[
        TeamConfig(id="backend", name="Backend Team", workspace="ws"),
        TeamConfig(id="soc", name="SOC Team", workspace="ws"),
    ],
    roles=[
        RoleDefinition(role_id="cto", name="CTO", is_primary_for_unit="engineering"),
        RoleDefinition(role_id="backend-lead", name="Backend Lead",
                       reports_to_role_id="cto", is_primary_for_unit="backend"),
        RoleDefinition(role_id="ciso", name="CISO", is_primary_for_unit="security"),
        RoleDefinition(role_id="soc-lead", name="SOC Lead",
                       reports_to_role_id="ciso", is_primary_for_unit="soc"),
    ],
))

# Backend Lead is D1-R1-T1-R1, SOC Lead is D2-R1-T1-R1
clearances = {
    address: RoleClearance(
        role_address=address,
        max_clearance=ConfidentialityLevel.CONFIDENTIAL,
        vetting_status=VettingStatus.ACTIVE,
    )
    for address in ("D1-R1-T1-R1", "D2-R1-T1-R1")
}
```

### Step 1: Create a Bilateral Standing Bridge

```python
from kailash.trust.pact import PactBridge

standing_bridge = PactBridge(
    id="bridge-eng-sec",
    role_a_address="D1-R1-T1-R1",  # Backend Lead
    role_b_address="D2-R1-T1-R1",  # SOC Lead
    bridge_type="standing",
    max_classification=ConfidentialityLevel.CONFIDENTIAL,
    bilateral=True,
    active=True,
)
```

### Step 2: Test Bilateral Access

```python
from kailash.trust.pact import can_access, KnowledgeItem
from kailash.trust import TrustPosture

eng_doc = KnowledgeItem(
    item_id="doc-backend-architecture",
    classification=ConfidentialityLevel.RESTRICTED,
    owning_unit_address="D1-R1-T1",  # Backend Team
)
sec_doc = KnowledgeItem(
    item_id="doc-incident-report",
    classification=ConfidentialityLevel.RESTRICTED,
    owning_unit_address="D2-R1-T1",  # SOC Team
)

# Without bridge: SOC Lead CANNOT access Backend Team data
without = can_access(
    role_address="D2-R1-T1-R1", knowledge_item=eng_doc,
    posture=TrustPosture.AUTONOMOUS, compiled_org=compiled,
    clearances=clearances, ksps=[], bridges=[],
)
assert without.allowed is False

# With bridge: SOC Lead CAN access Backend Team data
with_bridge = can_access(
    role_address="D2-R1-T1-R1", knowledge_item=eng_doc,
    posture=TrustPosture.AUTONOMOUS, compiled_org=compiled,
    clearances=clearances, ksps=[], bridges=[standing_bridge],
)
assert with_bridge.allowed is True
assert with_bridge.audit_details.get("access_path") == "bridge"
```

### Step 3: Unilateral Bridge

```python
unilateral = PactBridge(
    id="bridge-sec-reads-eng",
    role_a_address="D2-R1-T1-R1",  # SOC Lead (reader)
    role_b_address="D1-R1-T1-R1",  # Backend Lead (data owner)
    bridge_type="standing",
    max_classification=ConfidentialityLevel.CONFIDENTIAL,
    bilateral=False,
    active=True,
)

# A->B direction (SOC reads Eng): ALLOWED
a_to_b = can_access(
    role_address="D2-R1-T1-R1", knowledge_item=eng_doc,
    posture=TrustPosture.AUTONOMOUS, compiled_org=compiled,
    clearances=clearances, ksps=[], bridges=[unilateral],
)
assert a_to_b.allowed is True

# B->A direction (Eng reads SOC): DENIED
b_to_a = can_access(
    role_address="D1-R1-T1-R1", knowledge_item=sec_doc,
    posture=TrustPosture.AUTONOMOUS, compiled_org=compiled,
    clearances=clearances, ksps=[], bridges=[unilateral],
)
assert b_to_a.allowed is False
```

### Step 4: Bridge Classification Cap

```python
restricted_bridge = PactBridge(
    id="bridge-restricted",
    role_a_address="D2-R1-T1-R1",
    role_b_address="D1-R1-T1-R1",
    bridge_type="standing",
    max_classification=ConfidentialityLevel.RESTRICTED,
    bilateral=True, active=True,
)

confidential_doc = KnowledgeItem(
    item_id="doc-confidential",
    classification=ConfidentialityLevel.CONFIDENTIAL,
    owning_unit_address="D1-R1-T1",
)

# CONFIDENTIAL doc through RESTRICTED bridge: DENIED
capped = can_access(
    role_address="D2-R1-T1-R1", knowledge_item=confidential_doc,
    posture=TrustPosture.AUTONOMOUS, compiled_org=compiled,
    clearances=clearances, ksps=[], bridges=[restricted_bridge],
)
assert capped.allowed is False
```

### Step 5: Limit a Bridge with `shared_paths`

```python
scoped_bridge = PactBridge(
    id="bridge-scoped",
    role_a_address="D2-R1-T1-R1",
    role_b_address="D1-R1-T1-R1",
    bridge_type="scoped",
    max_classification=ConfidentialityLevel.CONFIDENTIAL,
    operational_scope=("incident_response", "security_audit"),
    shared_paths=("/incidents/*",),
    bilateral=False,
)

for path, expected in (("/incidents/2026-04", True), ("/design/api", False)):
    decision = can_access(
        role_address="D2-R1-T1-R1",
        knowledge_item=KnowledgeItem(
            item_id=f"doc-at-{path}",
            classification=ConfidentialityLevel.RESTRICTED,
            owning_unit_address="D1-R1-T1",
            path=path,
        ),
        posture=TrustPosture.AUTONOMOUS, compiled_org=compiled,
        clearances=clearances, ksps=[], bridges=[scoped_bridge],
    )
    assert decision.allowed is expected
```

Without `shared_paths`, the same bridge opens the item outside `/incidents` too:

```python
from dataclasses import replace

no_path_limit = can_access(
    role_address="D2-R1-T1-R1",
    knowledge_item=KnowledgeItem(
        item_id="design-doc",
        classification=ConfidentialityLevel.RESTRICTED,
        owning_unit_address="D1-R1-T1",
        path="/design/api",
    ),
    posture=TrustPosture.AUTONOMOUS, compiled_org=compiled,
    clearances=clearances, ksps=[],
    bridges=[replace(scoped_bridge, shared_paths=())],
)
assert no_path_limit.allowed is True
```

### Step 6: Ad-Hoc Bridge with Expiry

```python
from datetime import UTC, datetime, timedelta

ad_hoc = PactBridge(
    id="bridge-adhoc-001",
    role_a_address="D1-R1-T1-R1",
    role_b_address="D2-R1-T1-R1",
    bridge_type="ad_hoc",
    max_classification=ConfidentialityLevel.RESTRICTED,
    bilateral=True, active=True,
    expires_at=datetime.now(UTC) + timedelta(hours=4),
)

# Active: works
# After expiry: treated as non-existent
```

### Step 7: Inactive and Expired Bridges

Both inactive (`active=False`) and expired bridges are silently skipped during access evaluation. Access fails at Step 5 (no path found).

### Step 8: Bridges Are Role-Level

A bridge between Backend Lead and SOC Lead does NOT give the CTO access through the bridge. Bridges connect specific positions, not hierarchies.

## Common Mistakes

1. **Assuming inheritance** -- A bridge to a manager does not give their subordinates access. Use KSPs for unit-level sharing.

2. **Relying on `operational_scope` to block access** -- It is a record, not a check. Use `shared_paths` and `max_classification` to limit a bridge.

3. **Confusing bridge direction** -- In a unilateral bridge, `role_a` is the reader and `role_b` is the data owner's side. Get the direction right.

## Exercises

1. **Bilateral vs Unilateral**: Create one of each type. Verify that bilateral allows both directions while unilateral blocks the reverse.

2. **Scoped Bridge**: Create a scoped bridge with `shared_paths=("/incidents/*",)`. Test one item inside that path, one outside it, and one with no path. Explain each result.

3. **Expiry Behavior**: Create a bridge that expired 1 minute ago. Verify that `can_access()` returns denied with `step_failed == 5`.

## Key Takeaways

- Bridges provide role-to-role access paths (more surgical than KSPs)
- Three labels: standing, scoped and ad_hoc. The other fields set the real limits
- Bilateral bridges allow both directions; unilateral is one-way
- Bridges have classification caps, just like KSPs
- Bridges do not cascade to subordinates
- Expired and inactive bridges are silently ignored

## Next Chapter

[Chapter 8: GovernanceEngine](../../python/06-pact/08_governance_engine.py) -- The unified facade that combines compilation, clearance, envelopes, and access checks in one thread-safe interface.
