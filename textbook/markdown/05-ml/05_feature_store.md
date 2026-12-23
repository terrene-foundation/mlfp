# Chapter 5: FeatureStore

## Overview

FeatureStore is a shared home for computed features. You describe the features in a `FeatureSchema`, write rows with `materialize()`, and read them back with `get_features()`. You can ask for the latest values, or for the values as they were at a past moment. Reading past values correctly keeps future information out of your training data.

This chapter covers:

- Creating a FeatureStore on a DataFlow database
- Describing features with `FeatureSchema` and `FeatureField`
- Writing features with `materialize()`
- Reading the latest values with `get_features()`
- Reading values as of a past moment with `get_features(timestamp=...)`
- Reading a time window lazily with `FeatureGroup.materialize()`
- Adding computed columns with `@feature`
- Recording schema versions in a `FeatureRegistry`
- What to do when the fields change
- Why a tenant name does not protect data

## Prerequisites

| Requirement      | Details                                    |
| ---------------- | ------------------------------------------ |
| Python           | 3.11+                                      |
| kailash-ml       | `pip install kailash-ml`                   |
| kailash-dataflow | `pip install kailash-dataflow`             |
| polars           | Installed with kailash-ml                  |
| Prior chapters   | 1-4 (DataExplorer through FeatureEngineer) |
| Level            | Intermediate                               |

## Concepts

### Why a Feature Store?

Without a feature store, features are often computed separately in each notebook. This causes three problems:

- **Training/serving skew** -- Different code computes the features for training and for live predictions.
- **Feature duplication** -- Several teams compute the same features on their own.
- **Point-in-time leakage** -- Training data accidentally includes values from the future.

FeatureStore helps with all three. The definitions live in one place, the values are stored with the time they were true, and reads can stop at a chosen time.

### The Main Parts

| Part              | What It Is                                                                           |
| ----------------- | ------------------------------------------------------------------------------------ |
| `FeatureSchema`   | The list of feature columns, plus the entity column and the time column              |
| `FeatureGroup`    | A schema connected to a database, with optional computed columns                     |
| `FeatureStore`    | Writes and reads the rows                                                            |
| `FeatureRegistry` | Remembers every registered version of a schema. It does not change the stored tables |

An **entity** is the thing the features describe, such as a user. The store keeps its tables in a DataFlow database, so you do not write any SQL.

### Point-in-Time Reads

`get_features(schema, timestamp=T)` returns, for each entity, the newest row whose time is at or before `T`. Suppose a user paid 50 in January and 80 in February. A model for mid-January must see 50. If it sees 80, it has learned from the future.

This needs a `timestamp_column` in the schema. Without one, the store cannot tell old rows from new ones.

### Tenants

Every call needs a **tenant** name. Use `"_single"` when all the data has one owner, and set it once with `default_tenant_id="_single"` when you create the store.

> **Tenants do not separate data:** In kailash-ml 2.2.2, with the default DataFlow settings, rows are stored without their tenant. One tenant can read rows that another tenant wrote. Never rely on `tenant_id` to protect data. Give each customer a separate database.

## Key API Reference

| Class / Method                                                             | Purpose                                                                               |
| -------------------------------------------------------------------------- | ------------------------------------------------------------------------------------- |
| `FeatureStore(dataflow, default_tenant_id=None)`                           | Create a store on a DataFlow database                                                 |
| `fs.materialize(group, data)`                                              | Async. Write rows. Returns a dict with `row_count`, `lineage_hash`, `frame`, and more |
| `fs.get_features(schema, timestamp=None, entity_ids=None)`                 | Async. Read one row per entity: the latest, or as of `timestamp`                      |
| `FeatureSchema(name, version, fields, entity_id_column, timestamp_column)` | Describe the features                                                                 |
| `schema.with_features(fields)`                                             | Return a new schema with these fields and the next version number                     |
| `FeatureField(name, dtype, nullable=True)`                                 | Describe one feature column                                                           |
| `FeatureGroup(schema, dataflow=db)`                                        | Connect a schema to a database                                                        |
| `group.materialize(tenant_id, since, until)`                               | Read a time window. Returns a polars `LazyFrame`                                      |
| `group.add_feature(definition)`                                            | Return a new group with one more computed column                                      |
| `@feature(name=..., dtype=...)`                                            | Turn a function that returns a polars expression into a computed column               |
| `FeatureRegistry(dataflow)`                                                | Create a registry of schema versions                                                  |
| `registry.register(group)`                                                 | Async. Record a schema version                                                        |
| `registry.get(name, version)`                                              | Async. Look up one version                                                            |
| `registry.list()`                                                          | Async. List every version                                                             |

Note that `materialize()` does two different jobs: on a **store** it writes, and on a **group** it reads.

## Code Walkthrough

### Step 1: Create the Store

```python
from pathlib import Path

from dataflow import DataFlow
from kailash_ml.features import FeatureField, FeatureGroup, FeatureSchema, FeatureStore

db_file = Path("features.db").resolve()  # the full path of the file
db = DataFlow(f"sqlite:///{db_file}")
fs = FeatureStore(db, default_tenant_id="_single")
```

Give DataFlow the full path of a SQLite file, as shown. A relative path such as `sqlite:///features.db` fails here with "unable to open database file".

> **Import from kailash_ml.features:** FeatureStore does not accept the top-level `kailash_ml.FeatureSchema`. That class belongs to FeatureEngineer and TrainingPipeline.

### Step 2: Define a Schema and a Group

```python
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

group = FeatureGroup(schema, dataflow=db)
```

### Step 3: Write Features

The data holds 20 users, each measured on 1 January and again on 1 February.

> **Where await works:** In a notebook, you can run these lines as they are. In a `.py` file, `await` outside a function is a syntax error. Put the lines inside `async def main():` and call `asyncio.run(main())`, as the full script `textbook/python/05-ml/05_feature_store.py` does.

```python
from datetime import datetime

import polars as pl

january = pl.DataFrame({
    "user_id": [f"u{i}" for i in range(20)],
    "event_time": [datetime(2026, 1, 1)] * 20,
    "age": [25.0 + i for i in range(20)],
    "tenure_months": [1.0 + i * 2 for i in range(20)],
    "monthly_charges": [50.0 + i * 5.0 for i in range(20)],
})
february = january.with_columns(
    pl.lit(datetime(2026, 2, 1)).alias("event_time"),
    pl.col("tenure_months") + 1.0,
    pl.col("monthly_charges") + 30.0,
)

result = await fs.materialize(group, pl.concat([january, february]))
assert result["row_count"] == 40
assert result["lineage_hash"].startswith("sha256:")
```

The table is created on the first write. Writing the same rows again is safe: it creates no duplicates.

```python
await fs.materialize(group, pl.concat([january, february]))
assert await db.express.count("user_churn") == 40
```

### Step 4: Read the Latest Values

```python
latest = await fs.get_features(schema)
assert latest.height == 20  # one row per user

some = await fs.get_features(schema, entity_ids=["u0", "u1", "u2"])
assert some.height == 3

# Unknown entities are left out
missing = await fs.get_features(schema, entity_ids=["nonexistent"])
assert missing.height == 0
```

### Step 5: Read Values as of a Past Moment

```python
mid_january = await fs.get_features(
    schema, timestamp=datetime(2026, 1, 15), entity_ids=["u0"]
)
assert mid_january["monthly_charges"].to_list() == [50.0]

now = await fs.get_features(schema, entity_ids=["u0"])
assert now["monthly_charges"].to_list() == [80.0]
```

### Step 6: Read a Time Window Lazily

A `LazyFrame` is a query plan. You can add filters to it before `collect()` produces the result. You still get one row per user, the newest inside the window.

```python
window = group.materialize(
    tenant_id="_single", since=datetime(2026, 1, 15), until=datetime(2026, 3, 1)
)
assert isinstance(window, pl.LazyFrame)

high_charges = window.filter(pl.col("monthly_charges") > 100.0).collect()
assert high_charges.height == 15
```

### Step 7: Add a Computed Column

```python
from kailash_ml.features import feature

@feature(name="yearly_charges", dtype="float64")
def yearly_charges() -> pl.Expr:
    return pl.col("monthly_charges") * 12

group_with_yearly = group.add_feature(yearly_charges)
yearly = group_with_yearly.materialize(tenant_id="_single").collect()
assert "yearly_charges" in yearly.columns
```

### Step 8: Record Schema Versions

```python
from kailash_ml.errors import FeatureVersionImmutableError
from kailash_ml.features import FeatureRegistry

registry = FeatureRegistry(db)
await registry.register(group)

# A registered version cannot change
different_schema = FeatureSchema(
    name="user_churn",
    version=1,
    fields=[FeatureField(name="totally_different", dtype="float64")],
    entity_id_column="user_id",
)
try:
    await registry.register(FeatureGroup(different_schema))
    assert False, "Should reject a different schema under the same version"
except FeatureVersionImmutableError:
    pass

# with_features() makes version 2, and the registry records it
schema_v2 = schema.with_features(
    [*schema.fields, FeatureField(name="support_calls", dtype="int64")]
)
assert schema_v2.version == 2
await registry.register(FeatureGroup(schema_v2))
```

### Step 9: Change the Fields

The store names its table after the schema, without the version. So version 2 still uses the version 1 table, which has no `support_calls` column. Reading version 2 gives no error, but the new column is missing. Writing version 2 raises `FeatureStoreError`.

```python
old_rows = await fs.get_features(schema_v2)
assert "support_calls" not in old_rows.columns
```

Give the changed schema a new name, and it gets its own table:

```python
renamed = FeatureSchema(
    name="user_churn_with_support",
    fields=schema_v2.fields,
    entity_id_column="user_id",
    timestamp_column="event_time",
)
new_data = february.with_columns(pl.lit(3).alias("support_calls"))
await fs.materialize(FeatureGroup(renamed, dataflow=db), new_data)

new_rows = await fs.get_features(renamed, entity_ids=["u0"])
assert new_rows["support_calls"].to_list() == [3]
```

### Step 10: See That Tenants Share Data

Here `company_a` writes a row, and `company_b` can read it.

```python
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
assert seen_by_b["value"].to_list() == [1.0]  # company_a's row
```

### Step 11: Close the Database

```python
await db.close_async()
```

> **Nulls:** Fill or drop nulls before you write. In kailash-ml 2.2.2 the store rejects a null in any field, even one declared `nullable=True`.

## Common Mistakes

| Mistake                                                                | What Happens                                                | Fix                                                        |
| ---------------------------------------------------------------------- | ----------------------------------------------------------- | ---------------------------------------------------------- |
| Writing a null, or leaving out a feature column                        | `FeatureStoreError`                                         | Fill or drop nulls, and include every field in the schema  |
| Calling without a tenant                                               | `TenantRequiredError`                                       | Pass `tenant_id=`, or set `default_tenant_id` on the store |
| Using `tenant_id` to keep customers' data apart                        | Every tenant can read every row                             | Use one database per customer                              |
| Registering a different schema under the same name and version         | `FeatureVersionImmutableError`                              | Give the changed schema a new name                         |
| Changing the fields with only a new version number                     | Reads miss the new column; writes raise `FeatureStoreError` | Use a new schema name or a new database                    |
| Using a schema name that starts with a digit or has special characters | `ValueError`                                                | Use letters, digits, and underscores                       |
| Passing the top-level `kailash_ml.FeatureSchema`                       | `TypeError`                                                 | Import `FeatureSchema` from `kailash_ml.features`          |
| Not closing the database                                               | The program may not exit cleanly                            | Call `await db.close_async()` when done                    |

## Exercises

1. **Leakage check**: Read `monthly_charges` as of 15 January and as of 15 February. Which users changed? What would a model learn if you trained a January model on the February values?

2. **Schema evolution**: Try to register a schema with the same name and version but different fields. What error do you get? Then make version 2 with `with_features()` and read it. Which column is missing, and how do you fix that?

3. **Lazy reads**: Read a window with `group.materialize()` and add two filters before you call `collect()`. How many rows remain?

## Key Takeaways

- FeatureStore keeps feature definitions and values in one place, which helps to prevent training/serving skew.
- `fs.materialize()` writes rows, and repeating a write creates no duplicates.
- `get_features()` returns the latest values, and `get_features(timestamp=T)` returns the values as of `T`.
- `group.materialize()` reads a time window as a polars `LazyFrame`.
- `@feature` describes a computed column with a polars expression.
- `FeatureRegistry` freezes each schema version, but every version of a schema shares one table. When the fields change, use a new schema name or a new database.
- `tenant_id` does not keep customers' data apart. Use one database per customer.

## Next Chapter

Chapter 6 covers **ExperimentTracker** -- the engine that tracks experiment runs, parameters, step-based metrics, tags, and provides run comparison.
