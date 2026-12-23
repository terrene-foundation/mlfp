# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
# ════════════════════════════════════════════════════════════════════════
# Kailash SDK Textbook — ML / FeatureStore
# ════════════════════════════════════════════════════════════════════════
# OBJECTIVE: Define a feature schema, write feature rows to a store, then
#            read them back as they were at a chosen moment, so that
#            training data never contains future values.
# LEVEL: Intermediate
# PARITY: Python-only (kailash-ml has no Rust counterpart)
# VALIDATES: FeatureStore, FeatureSchema, FeatureField, FeatureGroup,
#            @feature, FeatureRegistry — FeatureStore.materialize(),
#            get_features(); FeatureGroup.materialize(), add_feature();
#            FeatureRegistry.register(), get(), list()
#
# Run: uv run python textbook/python/05-ml/05_feature_store.py
# ════════════════════════════════════════════════════════════════════════
"""

from __future__ import annotations

import asyncio
import logging
import tempfile
from datetime import datetime
from pathlib import Path

import polars as pl

from dataflow import DataFlow
from kailash_ml.errors import (
    FeatureStoreError,
    FeatureVersionImmutableError,
    TenantRequiredError,
)

# Import the schema classes from kailash_ml.features.  FeatureStore does not
# accept the top-level kailash_ml.FeatureSchema, which belongs to
# FeatureEngineer and TrainingPipeline.
from kailash_ml.features import (
    FeatureField,
    FeatureGroup,
    FeatureRegistry,
    FeatureSchema,
    FeatureStore,
    feature,
)

JANUARY = datetime(2026, 1, 1)
FEBRUARY = datetime(2026, 2, 1)


async def run_tutorial(db: DataFlow) -> None:
    # ── 1. Create the FeatureStore ──────────────────────────────────────
    # FeatureStore keeps its tables in a DataFlow database.  Every call
    # needs a tenant name.  "_single" is the name to use when all the data
    # has one owner.  Setting it here saves passing it to every call.
    #
    # The tenant name does NOT keep one customer's data apart from
    # another's (see section 14).  Use one database per customer.

    fs = FeatureStore(db, default_tenant_id="_single")
    assert isinstance(fs, FeatureStore)

    # ── 2. Define a FeatureSchema ───────────────────────────────────────
    # The schema names the feature columns, the column that identifies each
    # entity (here, a user), and the column that says when a value was true.

    schema = FeatureSchema(
        name="user_churn",
        version=1,
        fields=[
            FeatureField(name="age", dtype="float64"),
            FeatureField(name="tenure_months", dtype="float64"),
            FeatureField(name="monthly_charges", dtype="float64"),
        ],
        entity_id_column="user_id",
        timestamp_column="event_time",
    )
    assert schema.field_names == ["age", "tenure_months", "monthly_charges"]

    # ── 3. Wrap the schema in a FeatureGroup ────────────────────────────
    # A FeatureGroup connects a schema to a database.

    group = FeatureGroup(schema, dataflow=db)
    assert group.name == "user_churn"

    # ── 4. Create synthetic feature data ────────────────────────────────
    # 20 users, measured twice: on 1 January and on 1 February.  Their
    # charges go up by 30 in between.

    users = [f"u{i}" for i in range(20)]
    january = pl.DataFrame(
        {
            "user_id": users,
            "event_time": [JANUARY] * 20,
            "age": [25.0 + i for i in range(20)],
            "tenure_months": [1.0 + i * 2 for i in range(20)],
            "monthly_charges": [50.0 + i * 5.0 for i in range(20)],
        }
    )
    february = january.with_columns(
        pl.lit(FEBRUARY).alias("event_time"),
        pl.col("tenure_months") + 1.0,
        pl.col("monthly_charges") + 30.0,
    )

    # ── 5. materialize() — write the features to the store ──────────────
    # The table is created on the first write.  The result tells you how
    # many rows were written and gives a fingerprint of the data.

    result = await fs.materialize(group, pl.concat([january, february]))
    assert result["row_count"] == 40
    assert result["lineage_hash"].startswith("sha256:")

    # Writing the same rows again changes nothing: same fingerprint, and the
    # table still holds 40 rows.
    again = await fs.materialize(group, pl.concat([january, february]))
    assert again["lineage_hash"] == result["lineage_hash"]
    assert await db.express.count("user_churn") == 40

    # ── 6. get_features() — the latest values ───────────────────────────
    # You get one row per user, holding that user's newest values.

    latest = await fs.get_features(schema)
    assert isinstance(latest, pl.DataFrame)
    assert latest.height == 20
    assert latest.columns == ["user_id", "age", "tenure_months", "monthly_charges"]

    # ── 7. get_features() — chosen entities only ────────────────────────

    some = await fs.get_features(schema, entity_ids=["u0", "u1", "u2"])
    assert some.height == 3

    # Unknown entities are left out, so this result is empty
    missing = await fs.get_features(schema, entity_ids=["nonexistent"])
    assert missing.height == 0

    # ── 8. get_features(timestamp=) — values as of a past moment ────────
    # This is a point-in-time read.  For each user you get the newest row
    # whose event_time is at or before the timestamp.  A model for
    # mid-January must not see the February charges.

    mid_january = await fs.get_features(
        schema, timestamp=datetime(2026, 1, 15), entity_ids=["u0"]
    )
    assert mid_january["monthly_charges"].to_list() == [50.0]

    now = await fs.get_features(schema, entity_ids=["u0"])
    assert now["monthly_charges"].to_list() == [80.0]

    # Before the first measurement, nothing was known
    too_early = await fs.get_features(schema, timestamp=datetime(2025, 1, 1))
    assert too_early.height == 0

    # ── 9. FeatureGroup.materialize() — read a time window lazily ───────
    # On a group, materialize() reads.  It returns a polars LazyFrame: a
    # query plan you can extend before you collect() the result.  You still
    # get one row per user, the newest inside the window.

    window = group.materialize(
        tenant_id="_single", since=datetime(2026, 1, 15), until=datetime(2026, 3, 1)
    )
    assert isinstance(window, pl.LazyFrame)
    high_charges = window.filter(pl.col("monthly_charges") > 100.0).collect()
    assert high_charges.height == 15

    # ── 10. @feature — a column computed from other columns ─────────────
    # The function returns a polars expression.  add_feature() returns a new
    # group and leaves the original unchanged.

    @feature(name="yearly_charges", dtype="float64")
    def yearly_charges() -> pl.Expr:
        return pl.col("monthly_charges") * 12

    group_with_yearly = group.add_feature(yearly_charges)
    yearly = group_with_yearly.materialize(tenant_id="_single").collect()
    assert "yearly_charges" in yearly.columns
    u0 = yearly.filter(pl.col("user_id") == "u0")
    assert u0["yearly_charges"].to_list() == [960.0]
    assert len(group.features) == 0

    # ── 11. FeatureRegistry — a record of every schema version ──────────

    registry = FeatureRegistry(db)
    await registry.register(group)

    # Registering the same schema again is safe
    await registry.register(group)

    groups = await registry.list()
    assert [(g.name, g.version) for g in groups] == [("user_churn", 1)]

    found = await registry.get("user_churn", 1)
    assert found.content_hash == schema.content_hash

    # ── 12. A registered version cannot change ──────────────────────────

    different_schema = FeatureSchema(
        name="user_churn",  # Same name and version as before
        version=1,
        fields=[FeatureField(name="totally_different", dtype="float64")],
        entity_id_column="user_id",
    )

    try:
        await registry.register(FeatureGroup(different_schema))
        assert False, "Should reject a different schema under the same version"
    except FeatureVersionImmutableError:
        pass  # Expected: version 1 is frozen

    # with_features() makes version 2, and the registry records it
    schema_v2 = schema.with_features(
        [*schema.fields, FeatureField(name="support_calls", dtype="int64")]
    )
    assert schema_v2.version == 2
    await registry.register(FeatureGroup(schema_v2))
    assert len(await registry.list()) == 2

    # ── 13. Changed fields need a new schema name ───────────────────────
    # The store names its table after the schema, without the version.  So
    # version 2 still uses the version 1 table, which has no support_calls
    # column.  Reading version 2 gives no error, but the column is missing.

    old_rows = await fs.get_features(schema_v2)
    assert old_rows.height == 20
    assert "support_calls" not in old_rows.columns

    # Writing version 2 fails.  The store also logs each failed write.  This
    # failure is on purpose, so we turn logging off for this one call.
    new_data = february.with_columns(pl.lit(3).alias("support_calls"))
    logging.disable(logging.CRITICAL)
    try:
        await fs.materialize(FeatureGroup(schema_v2, dataflow=db), new_data)
        assert False, "Should raise FeatureStoreError for the missing column"
    except FeatureStoreError:
        pass  # Expected: the table has no support_calls column
    finally:
        logging.disable(logging.NOTSET)

    # Give the changed schema a new name, and it gets its own table
    renamed = FeatureSchema(
        name="user_churn_with_support",
        fields=schema_v2.fields,
        entity_id_column="user_id",
        timestamp_column="event_time",
    )
    await fs.materialize(FeatureGroup(renamed, dataflow=db), new_data)
    new_rows = await fs.get_features(renamed, entity_ids=["u0"])
    assert new_rows["support_calls"].to_list() == [3]

    # ── 14. A tenant name does not separate data ────────────────────────
    # In kailash-ml 2.2.2, with the default DataFlow settings, rows are
    # stored without their tenant.  Here "company_a" writes a row, and
    # "company_b" can read it.  Never rely on tenant_id to protect data:
    # give each customer a separate database.

    shared_schema = FeatureSchema(
        name="shared_table",
        fields=[FeatureField(name="value", dtype="float64")],
        entity_id_column="entity_id",
    )
    await fs.materialize(
        FeatureGroup(shared_schema, dataflow=db),
        pl.DataFrame({"entity_id": ["a"], "value": [1.0]}),
        tenant_id="company_a",
    )
    seen_by_b = await fs.get_features(shared_schema, tenant_id="company_b")
    assert seen_by_b["value"].to_list() == [1.0], "company_b sees company_a's row"

    # ── 15. Edge case: nulls are rejected ───────────────────────────────
    # Fill or drop nulls before you write.  In kailash-ml 2.2.2 the store
    # rejects a null in any field, even one declared nullable=True.

    strict_schema = FeatureSchema(
        name="strict_features",
        fields=[FeatureField(name="value", dtype="float64", nullable=False)],
        entity_id_column="entity_id",
    )
    null_data = pl.DataFrame({"entity_id": ["a", "b"], "value": [1.0, None]})

    logging.disable(logging.CRITICAL)
    try:
        await fs.materialize(FeatureGroup(strict_schema, dataflow=db), null_data)
        assert False, "Should raise FeatureStoreError for a null value"
    except FeatureStoreError:
        pass  # Expected: the database refuses the null
    finally:
        logging.disable(logging.NOTSET)

    # ── 16. Edge case: no tenant ────────────────────────────────────────

    try:
        await FeatureStore(db).get_features(schema)
        assert False, "Should raise TenantRequiredError without a tenant"
    except TenantRequiredError:
        pass  # Expected: pass tenant_id=, or set default_tenant_id

    # ── 17. Edge case: invalid schema name ──────────────────────────────
    # The name becomes a table name, so only letters, digits, and
    # underscores are allowed, and it cannot start with a digit.

    try:
        FeatureSchema(
            name="1invalid!", fields=[FeatureField(name="value", dtype="float64")]
        )
        assert False, "Should raise ValueError for an invalid name"
    except ValueError:
        pass  # Expected: invalid name


async def main() -> None:
    with tempfile.TemporaryDirectory() as tmp_dir:
        db = DataFlow(f"sqlite:///{Path(tmp_dir) / 'features.db'}")
        try:
            await run_tutorial(db)
        finally:
            # ── 18. Clean up ─────────────────────────────────────────────
            # Always close the database so that the program exits cleanly.
            await db.close_async()

    print("PASS: 05-ml/05_feature_store")


asyncio.run(main())
