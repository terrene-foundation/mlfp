# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
# ════════════════════════════════════════════════════════════════════════
# Kailash SDK Textbook — PACT / Knowledge Items & Share Policies
# ════════════════════════════════════════════════════════════════════════
# OBJECTIVE: Create and classify knowledge items with compartments
# LEVEL: Advanced
# PARITY: Python-only — KSP integration is Python-specific
# VALIDATES: KnowledgeItem, KnowledgeSharePolicy, can_access() step 4d
#            (a KSP can allow or deny, and a denial blocks bridges)
#
# Run: uv run python textbook/python/06-pact/06_knowledge.py
# ════════════════════════════════════════════════════════════════════════
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from kailash.trust import ConfidentialityLevel, TrustPosture
from kailash.trust.pact import (
    AccessDecision,
    KnowledgeItem,
    KnowledgeSharePolicy,
    PactBridge,
    RoleClearance,
    RoleDefinition,
    VettingStatus,
    can_access,
    compile_org,
)
from kailash.trust.pact.config import DepartmentConfig, OrgDefinition, TeamConfig

# ── 1. Create a KnowledgeItem ────────────────────────────────────────
# KnowledgeItem is the target object in access decisions. It carries a
# classification level, owning unit, and optional compartments.

public_doc = KnowledgeItem(
    item_id="doc-company-handbook",
    classification=ConfidentialityLevel.PUBLIC,
    owning_unit_address="D1",
    description="Employee handbook - public information",
)

assert public_doc.item_id == "doc-company-handbook"
assert public_doc.classification == ConfidentialityLevel.PUBLIC
assert public_doc.owning_unit_address == "D1"
assert len(public_doc.compartments) == 0

# ── 2. KnowledgeItem is frozen ───────────────────────────────────────

try:
    public_doc.classification = ConfidentialityLevel.SECRET  # type: ignore[misc]
    assert False, "Should raise FrozenInstanceError"
except AttributeError:
    pass  # Expected: frozen=True prevents mutation

# ── 3. Classified items with compartments ────────────────────────────

secret_investigation = KnowledgeItem(
    item_id="case-2026-001",
    classification=ConfidentialityLevel.SECRET,
    owning_unit_address="D1-R1-T1",
    compartments=frozenset({"aml-cases", "sanctions"}),
    description="Active AML investigation case file",
)

assert secret_investigation.classification == ConfidentialityLevel.SECRET
assert "aml-cases" in secret_investigation.compartments
assert "sanctions" in secret_investigation.compartments
assert len(secret_investigation.compartments) == 2

# ── 4. Classification levels for different data types ────────────────

items_by_level = {
    "public": KnowledgeItem(
        item_id="press-release",
        classification=ConfidentialityLevel.PUBLIC,
        owning_unit_address="D1",
    ),
    "restricted": KnowledgeItem(
        item_id="internal-memo",
        classification=ConfidentialityLevel.RESTRICTED,
        owning_unit_address="D1",
    ),
    "confidential": KnowledgeItem(
        item_id="salary-data",
        classification=ConfidentialityLevel.CONFIDENTIAL,
        owning_unit_address="D2",
    ),
    "secret": KnowledgeItem(
        item_id="merger-plans",
        classification=ConfidentialityLevel.SECRET,
        owning_unit_address="D1",
        compartments=frozenset({"board-only"}),
    ),
    "top_secret": KnowledgeItem(
        item_id="security-keys",
        classification=ConfidentialityLevel.TOP_SECRET,
        owning_unit_address="D1",
        compartments=frozenset({"infosec", "key-management"}),
    ),
}

assert len(items_by_level) == 5

# ── 5. KnowledgeSharePolicy (KSP) — cross-unit sharing ──────────────
# KSPs grant one organizational unit read access to another's knowledge.
# They are directional: source shares WITH target.

ksp = KnowledgeSharePolicy(
    id="ksp-eng-to-finance",
    source_unit_address="D1",  # Engineering shares
    target_unit_address="D2",  # Finance receives
    max_classification=ConfidentialityLevel.RESTRICTED,
    created_by_role_address="D1-R1",
    active=True,
)

assert ksp.source_unit_address == "D1"
assert ksp.target_unit_address == "D2"
assert ksp.max_classification == ConfidentialityLevel.RESTRICTED
assert ksp.active is True
assert ksp.expires_at is None  # No expiry

# ── 6. KSP is frozen ─────────────────────────────────────────────────

try:
    ksp.active = False  # type: ignore[misc]
    assert False, "Should raise FrozenInstanceError"
except AttributeError:
    pass  # Expected: frozen=True

# ── 7. KSP with compartment restrictions ────────────────────────────
# Compartments on a KSP restrict which compartments can be shared. If the
# KSP lists any compartments, an item passes only if every compartment it
# has is on that list. If the KSP lists none, there is NO compartment limit.
# Section 11 shows both cases.

compartmented_ksp = KnowledgeSharePolicy(
    id="ksp-compliance-share",
    source_unit_address="D1-R1-T1",
    target_unit_address="D2",
    max_classification=ConfidentialityLevel.CONFIDENTIAL,
    compartments=frozenset({"compliance-reports"}),
    created_by_role_address="D1-R1",
    active=True,
)

assert "compliance-reports" in compartmented_ksp.compartments

# ── 8. KSP with expiry ──────────────────────────────────────────────

expiring_ksp = KnowledgeSharePolicy(
    id="ksp-temp",
    source_unit_address="D1",
    target_unit_address="D2",
    max_classification=ConfidentialityLevel.RESTRICTED,
    created_by_role_address="D1-R1",
    active=True,
    expires_at=datetime.now(UTC) + timedelta(days=30),
)

assert expiring_ksp.expires_at is not None

# ── 9. KSP in action — cross-department access ───────────────────────
# Build a small org to demonstrate KSP-granted access.

org_def = OrgDefinition(
    org_id="ksp-demo",
    name="KSP Demo",
    departments=[
        DepartmentConfig(department_id="eng", name="Engineering"),
        DepartmentConfig(department_id="fin", name="Finance"),
    ],
    roles=[
        RoleDefinition(role_id="cto", name="CTO", is_primary_for_unit="eng"),
        RoleDefinition(role_id="cfo", name="CFO", is_primary_for_unit="fin"),
        RoleDefinition(
            role_id="analyst",
            name="Financial Analyst",
            reports_to_role_id="cfo",
        ),
    ],
)

compiled = compile_org(org_def)

clearances = {
    "D2-R1-R1": RoleClearance(
        role_address="D2-R1-R1",
        max_clearance=ConfidentialityLevel.RESTRICTED,
        vetting_status=VettingStatus.ACTIVE,
    ),
}

eng_memo = KnowledgeItem(
    item_id="eng-status-update",
    classification=ConfidentialityLevel.RESTRICTED,
    owning_unit_address="D1",  # Owned by Engineering
)

# Without KSP: Finance analyst cannot access Engineering data.
# No path exists at all, so step 5 denies.
without_ksp = can_access(
    role_address="D2-R1-R1",
    knowledge_item=eng_memo,
    posture=TrustPosture.AUTONOMOUS,
    compiled_org=compiled,
    clearances=clearances,
    ksps=[],
    bridges=[],
)

assert without_ksp.allowed is False
assert without_ksp.step_failed == 5

# With KSP: Finance analyst gets cross-department access
cross_dept_ksp = KnowledgeSharePolicy(
    id="ksp-eng-fin",
    source_unit_address="D1",
    target_unit_address="D2",
    max_classification=ConfidentialityLevel.RESTRICTED,
    created_by_role_address="D1-R1",
    active=True,
)

with_ksp = can_access(
    role_address="D2-R1-R1",
    knowledge_item=eng_memo,
    posture=TrustPosture.AUTONOMOUS,
    compiled_org=compiled,
    clearances=clearances,
    ksps=[cross_dept_ksp],
    bridges=[],
)

assert with_ksp.allowed is True
assert with_ksp.audit_details.get("step") == "4d"
assert with_ksp.audit_details.get("access_path") == "ksp"

# ── 10. KSP classification cap ──────────────────────────────────────
# KSP max_classification limits what can be shared. A CONFIDENTIAL item
# cannot be shared through a RESTRICTED-capped KSP.

confidential_eng_doc = KnowledgeItem(
    item_id="eng-confidential",
    classification=ConfidentialityLevel.CONFIDENTIAL,
    owning_unit_address="D1",
)

# Upgrade analyst clearance for this test
clearances_upgraded = {
    "D2-R1-R1": RoleClearance(
        role_address="D2-R1-R1",
        max_clearance=ConfidentialityLevel.CONFIDENTIAL,
        vetting_status=VettingStatus.ACTIVE,
    ),
}

# The KSP covers this request: Engineering shares with Finance. But it only
# allows RESTRICTED items, so the KSP itself denies, at step 4 (4d).
capped = can_access(
    role_address="D2-R1-R1",
    knowledge_item=confidential_eng_doc,
    posture=TrustPosture.AUTONOMOUS,
    compiled_org=compiled,
    clearances=clearances_upgraded,
    ksps=[cross_dept_ksp],  # max_classification=RESTRICTED
    bridges=[],
)

assert capped.allowed is False
assert capped.step_failed == 4  # The KSP denies; compare step 5 in section 9
assert capped.audit_details["step"] == "4d"
assert capped.audit_details["access_path"] == "ksp_deny"
assert capped.audit_details["deny_code"] == "classification_ceiling"

# A KSP denial is final: bridges are not checked after it. (A bridge links
# two roles; see 07_bridges.py.) On its own, this bridge allows the request.
bridge = PactBridge(
    id="bridge-analyst-cto",
    role_a_address="D2-R1-R1",  # Financial Analyst
    role_b_address="D1-R1",  # CTO
    bridge_type="standing",
    max_classification=ConfidentialityLevel.CONFIDENTIAL,
)

bridge_only = can_access(
    role_address="D2-R1-R1",
    knowledge_item=confidential_eng_doc,
    posture=TrustPosture.AUTONOMOUS,
    compiled_org=compiled,
    clearances=clearances_upgraded,
    ksps=[],
    bridges=[bridge],
)
assert bridge_only.allowed is True
assert bridge_only.audit_details["step"] == "4e"

# Together with the KSP, the same bridge no longer helps.
ksp_and_bridge = can_access(
    role_address="D2-R1-R1",
    knowledge_item=confidential_eng_doc,
    posture=TrustPosture.AUTONOMOUS,
    compiled_org=compiled,
    clearances=clearances_upgraded,
    ksps=[cross_dept_ksp],
    bridges=[bridge],
)
assert ksp_and_bridge.allowed is False
assert ksp_and_bridge.step_failed == 4

# Several KSPs can cover one request. Then one KSP that allows is enough.
confidential_ksp = KnowledgeSharePolicy(
    id="ksp-eng-fin-confidential",
    source_unit_address="D1",
    target_unit_address="D2",
    max_classification=ConfidentialityLevel.CONFIDENTIAL,
    created_by_role_address="D1-R1",
)

one_allows = can_access(
    role_address="D2-R1-R1",
    knowledge_item=confidential_eng_doc,
    posture=TrustPosture.AUTONOMOUS,
    compiled_org=compiled,
    clearances=clearances_upgraded,
    ksps=[cross_dept_ksp, confidential_ksp],
    bridges=[],
)
assert one_allows.allowed is True
assert one_allows.audit_details["ksp_id"] == "ksp-eng-fin-confidential"

# ── 11. An empty KSP field means NO LIMIT ───────────────────────────
# The analyst has CONFIDENTIAL clearance but holds no compartments. The
# item below is CONFIDENTIAL, so step 3 does not check compartments. (It
# does for SECRET and TOP_SECRET items.) Only the KSP can protect it.

aml_report = KnowledgeItem(
    item_id="aml-report",
    classification=ConfidentialityLevel.CONFIDENTIAL,
    owning_unit_address="D1",
    compartments=frozenset({"aml-cases"}),
)


def share(compartments: set[str]) -> AccessDecision:
    """Ask for the AML report under a KSP with these compartments."""
    policy = KnowledgeSharePolicy(
        id="ksp-compartments",
        source_unit_address="D1",
        target_unit_address="D2",
        max_classification=ConfidentialityLevel.CONFIDENTIAL,
        compartments=frozenset(compartments),
    )
    return can_access(
        role_address="D2-R1-R1",
        knowledge_item=aml_report,
        posture=TrustPosture.AUTONOMOUS,
        compiled_org=compiled,
        clearances=clearances_upgraded,
        ksps=[policy],
        bridges=[],
    )


# The KSP lists the item's compartment
assert share({"aml-cases"}).allowed is True

# The KSP lists other compartments only
refused = share({"compliance-reports"})
assert refused.allowed is False
assert refused.step_failed == 4
assert refused.audit_details["deny_code"] == "compartment_scope"

# The KSP lists nothing, so this check is skipped
assert share(set()).allowed is True

# The other optional KSP fields work the same way. Left out, they set no
# limit. So fill in every limit that you want.
defaults = cross_dept_ksp
assert defaults.compartments == frozenset()  # Any compartment
assert defaults.shared_paths == ()  # Any path
assert defaults.shared_types == frozenset()  # Any knowledge type
assert defaults.shared_classifications == frozenset()  # Any level up to the cap
assert defaults.min_clearance is None  # No extra clearance rule
assert defaults.conditions == {}  # Any time, any environment
assert defaults.expires_at is None  # Never expires

# ── 12. Owning unit semantics ───────────────────────────────────────
# The owning_unit_address determines containment. It should be a D or T
# prefix, not a role address.

team_owned = KnowledgeItem(
    item_id="team-retro-notes",
    classification=ConfidentialityLevel.RESTRICTED,
    owning_unit_address="D1-R1-T1",  # Owned by a team under Engineering
)

dept_owned = KnowledgeItem(
    item_id="dept-budget",
    classification=ConfidentialityLevel.RESTRICTED,
    owning_unit_address="D1",  # Owned by the department itself
)

# Both have different containment scope but use the same pattern
assert team_owned.owning_unit_address.startswith("D1")
assert dept_owned.owning_unit_address == "D1"

print("PASS: 06-pact/06_knowledge")
