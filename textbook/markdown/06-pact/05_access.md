# Chapter 5: 5-Step Access Enforcement

## Overview

Addresses, clearances, postures and compartments come together in the **5-step access algorithm**. The function `can_access()` decides whether a role can access a knowledge item. It is fail-closed: if a step fails or no access path is found, access is denied. It does not look at envelopes. Those limit actions, and `GovernanceEngine.verify_action()` checks them. This chapter walks through every step with concrete examples.

## Prerequisites

- [Chapter 3: Knowledge Clearance](03_clearance.md)
- [Chapter 4: Operating Envelopes](04_envelopes.md)

## Concepts

### The Five Steps

| Step | Check                                                                        | Failure Means                                    |
| ---- | ---------------------------------------------------------------------------- | ------------------------------------------------ |
| 1    | Clearance exists and vetting is ACTIVE                                       | No valid clearance for this role                 |
| 2    | Effective clearance >= item classification                                   | Role cannot see data at this level               |
| 3    | For SECRET and TOP_SECRET items: NDA signed, and role holds all compartments | No signed NDA, or a missing compartment          |
| 4    | Look for an access path (4a to 4e)                                           | A share policy covers the request but refuses it |
| 5    | Fail-closed default                                                          | No access path found                             |

### Fail-Closed Design

If no step explicitly grants access, the answer is DENY. There is no "default allow." This is a security-critical design choice: bugs in access logic result in denied access (safe) rather than granted access (dangerous).

### Access Paths (Step 4)

Step 4 checks multiple access paths in order:

- **4a**: Same unit -- the role is inside the department or team that owns the item. A team member can also read items owned by the department above the team.
- **4b**: Downward visibility -- the role is above the item's unit in the hierarchy
- **4c**: Team inherits department -- the item's owner is part of the role's own address. Step 4a already covers the usual cases.
- **4d**: Knowledge Share Policy (KSP) -- cross-unit sharing agreement
- **4e**: Bridge -- role-to-role cross-boundary access

The first path that matches allows the request. Step 4d can also **deny**. If a KSP covers the request but does not allow it, access stops there with `step_failed == 4`, and bridges are not checked. Chapter 6 shows an example. If no path matches at all, the answer is `step_failed == 5`.

## Key API

| Class / Function      | Purpose                                                                |
| --------------------- | ---------------------------------------------------------------------- |
| `can_access(...)`     | The 5-step access decision function                                    |
| `AccessDecision`      | Result with `allowed`, `step_failed`, `reason`, `audit_details`        |
| `explain_access(...)` | Human-readable trace of all 5 steps                                    |
| `KnowledgeItem`       | The target object (item_id, classification, owning_unit, compartments) |

## Code Walkthrough

### Step 1: Set Up a Realistic Organization

```python
from kailash.trust.pact import compile_org, RoleDefinition, RoleClearance, VettingStatus
from kailash.trust.pact.config import OrgDefinition, DepartmentConfig, TeamConfig
from kailash.trust import ConfidentialityLevel, TrustPosture

org_def = OrgDefinition(
    org_id="access-demo", name="Access Demo Corp",
    departments=[
        DepartmentConfig(department_id="engineering", name="Engineering"),
        DepartmentConfig(department_id="finance", name="Finance"),
    ],
    teams=[TeamConfig(id="backend", name="Backend Team", workspace="ws")],
    roles=[
        RoleDefinition(role_id="cto", name="CTO", is_primary_for_unit="engineering"),
        RoleDefinition(role_id="backend-lead", name="Backend Lead",
                       reports_to_role_id="cto", is_primary_for_unit="backend"),
        RoleDefinition(role_id="dev-1", name="Developer 1",
                       reports_to_role_id="backend-lead"),
        RoleDefinition(role_id="cfo", name="CFO", is_primary_for_unit="finance"),
        RoleDefinition(role_id="accountant", name="Accountant",
                       reports_to_role_id="cfo"),
    ],
)
compiled = compile_org(org_def)
```

### Step 2: Define Clearances and Knowledge Items

```python
from kailash.trust.pact import KnowledgeItem, can_access

clearances = {
    "D1-R1": RoleClearance(role_address="D1-R1",
        max_clearance=ConfidentialityLevel.SECRET,
        compartments=frozenset({"engineering-internal"}),
        vetting_status=VettingStatus.ACTIVE,
        nda_signed=True),  # Needed for SECRET and TOP_SECRET items
    "D1-R1-T1-R1-R1": RoleClearance(role_address="D1-R1-T1-R1-R1",
        max_clearance=ConfidentialityLevel.RESTRICTED,
        vetting_status=VettingStatus.ACTIVE),
    "D2-R1": RoleClearance(role_address="D2-R1",
        max_clearance=ConfidentialityLevel.SECRET,
        compartments=frozenset({"financial-records"}),
        vetting_status=VettingStatus.ACTIVE,
        nda_signed=True),
}

eng_doc = KnowledgeItem(
    item_id="doc-arch-review",
    classification=ConfidentialityLevel.RESTRICTED,
    owning_unit_address="D1-R1-T1",
    description="Architecture review document",
)
```

### Step 3: Step 1 Failure -- No Clearance

```python
decision = can_access(
    role_address="D1-R1-T1-R1-R1", knowledge_item=eng_doc,
    posture=TrustPosture.AUTONOMOUS, compiled_org=compiled,
    clearances={}, ksps=[], bridges=[],  # Empty clearances
)
assert decision.allowed is False
assert decision.step_failed == 1
```

### Step 4: Step 2 Failure -- Classification Exceeds Clearance

```python
finance_report = KnowledgeItem(
    item_id="quarterly", classification=ConfidentialityLevel.CONFIDENTIAL,
    owning_unit_address="D2",
)

# Developer has RESTRICTED clearance, report is CONFIDENTIAL
decision = can_access(
    role_address="D1-R1-T1-R1-R1", knowledge_item=finance_report,
    posture=TrustPosture.AUTONOMOUS, compiled_org=compiled,
    clearances=clearances, ksps=[], bridges=[],
)
assert decision.allowed is False
assert decision.step_failed == 2

# CTO has SECRET clearance, but the TOOL posture caps it at RESTRICTED
decision = can_access(
    role_address="D1-R1", knowledge_item=finance_report,
    posture=TrustPosture.TOOL, compiled_org=compiled,
    clearances=clearances, ksps=[], bridges=[],
)
assert decision.step_failed == 2

# The SUPERVISED ceiling is CONFIDENTIAL. The same request passes step 2
# and stops at step 5: the CTO has no path to a Finance document.
decision = can_access(
    role_address="D1-R1", knowledge_item=finance_report,
    posture=TrustPosture.SUPERVISED, compiled_org=compiled,
    clearances=clearances, ksps=[], bridges=[],
)
assert decision.step_failed == 5
```

### Step 5: Step 3 Failure -- NDA and Compartments

Step 3 runs only for SECRET and TOP_SECRET items. It first checks that the role has a signed NDA. Then it checks the compartments.

```python
secret_doc = KnowledgeItem(
    item_id="secret-plan", classification=ConfidentialityLevel.SECRET,
    owning_unit_address="D1",
    compartments=frozenset({"engineering-internal"}),
)

# First check: a CFO clearance without a signed NDA
no_nda = {
    "D2-R1": RoleClearance(role_address="D2-R1",
        max_clearance=ConfidentialityLevel.SECRET,
        compartments=frozenset({"financial-records"}),
        vetting_status=VettingStatus.ACTIVE),  # nda_signed is False by default
}
decision = can_access(
    role_address="D2-R1", knowledge_item=secret_doc,
    posture=TrustPosture.AUTONOMOUS, compiled_org=compiled,
    clearances=no_nda, ksps=[], bridges=[],
)
assert decision.step_failed == 3
assert decision.audit_details["detail"] == "nda_not_signed"

# Second check: the CFO signed the NDA but holds the compartment
# "financial-records", not "engineering-internal"
decision = can_access(
    role_address="D2-R1", knowledge_item=secret_doc,
    posture=TrustPosture.AUTONOMOUS, compiled_org=compiled,
    clearances=clearances, ksps=[], bridges=[],
)
assert decision.allowed is False
assert decision.step_failed == 3
assert decision.audit_details["missing_compartments"] == ["engineering-internal"]
```

### Step 6: Step 4a -- Same Unit Access

```python
# Developer accessing a document owned by their own team
decision = can_access(
    role_address="D1-R1-T1-R1-R1", knowledge_item=eng_doc,
    posture=TrustPosture.AUTONOMOUS, compiled_org=compiled,
    clearances=clearances, ksps=[], bridges=[],
)
assert decision.allowed is True
```

### Step 7: Step 4b -- Downward Visibility

```python
# CTO at D1-R1 can see everything under D1-R1-*
decision = can_access(
    role_address="D1-R1", knowledge_item=eng_doc,
    posture=TrustPosture.AUTONOMOUS, compiled_org=compiled,
    clearances=clearances, ksps=[], bridges=[],
)
assert decision.allowed is True
```

### Step 8: Step 5 -- Fail-Closed Default

```python
# CFO trying to access engineering doc -- different department, no policy
decision = can_access(
    role_address="D2-R1", knowledge_item=eng_doc,
    posture=TrustPosture.AUTONOMOUS, compiled_org=compiled,
    clearances=clearances, ksps=[], bridges=[],
)
assert decision.allowed is False
assert decision.step_failed == 5  # No access path found
```

### Step 9: Explain Access

```python
from kailash.trust.pact import explain_access

trace = explain_access(
    role_address="D1-R1-T1-R1-R1", knowledge_item=eng_doc,
    posture=TrustPosture.AUTONOMOUS, compiled_org=compiled,
    clearances=clearances, ksps=[], bridges=[],
)
print(trace)
# Shows PASS for steps 1 and 2, SKIPPED for step 3 (the item is not SECRET),
# then "Step 4a: same unit -- YES" and the result: ALLOWED
```

## Common Mistakes

1. **Passing empty clearances** -- The most common integration bug. If the clearances dict is empty, every access check fails at Step 1.

2. **Confusing posture with clearance** -- You pass the posture with each access check, and it can change from call to call. Clearance is stored for each role. The lower of the two decides.

3. **Forgetting `nda_signed=True`** -- A role with SECRET clearance and the right compartments is still denied at Step 3 if its NDA is not signed.

4. **Not checking `step_failed`** -- The `AccessDecision` tells you exactly which step failed. Use this for debugging, not just checking `allowed`.

## Exercises

1. **All Five Steps**: Create scenarios that trigger failure at each of the five steps. For Step 4 you need a KSP, which Chapter 6 explains. Verify with `assert decision.step_failed == N`.

2. **Posture Sweep**: Take a single access request and run it at all five posture levels. Document which postures allow access and which deny it.

3. **Audit Trail**: Use `explain_access()` to generate a human-readable trace. Parse the output and verify it mentions each step.

## Key Takeaways

- The 5-step algorithm is the single access control decision point in PACT
- Steps are evaluated in order; the first failure short-circuits
- Step 4 checks multiple structural and policy paths (same unit, downward, KSP, bridge)
- Step 5 is the fail-closed default: no path means no access
- `explain_access()` provides a debuggable trace of every step

## Next Chapter

[Chapter 6: Knowledge Items & Share Policies](06_knowledge.md) -- Create classified knowledge items and cross-unit sharing agreements.
