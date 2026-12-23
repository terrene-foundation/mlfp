# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
# ════════════════════════════════════════════════════════════════════════
# Kailash SDK Textbook — DataFlow / Express CRUD
# ════════════════════════════════════════════════════════════════════════
# OBJECTIVE: Perform Create, Read, Update, Delete operations using
#            the Express API (db.express)
# LEVEL: Basic
# PARITY: Full — Rust has equivalent express module with same operations
# VALIDATES: db.express.create(), read(), update(), delete(), list(),
#            count()
#
# Run: uv run python textbook/python/01-dataflow/02_express_crud.py
# ════════════════════════════════════════════════════════════════════════
"""

from __future__ import annotations

import asyncio
import os
import tempfile

from dataflow import DataFlow

# ── Setup ───────────────────────────────────────────────────────────

tmp_dir = tempfile.TemporaryDirectory()
db_path = os.path.join(tmp_dir.name, "textbook_dataflow_02.db")
db = DataFlow(database_url=f"sqlite:///{db_path}")


# You choose each record's id. Declaring "id: str" lets you use readable
# ids such as "task-1". In a real app, str(uuid.uuid4()) is a common choice.


@db.model
class Task:
    id: str
    title: str
    description: str
    priority: int
    done: bool = False


async def main():
    await db.initialize()

    # ── 1. CREATE — insert a new record ─────────────────────────────
    # express.create(model_name, data_dict) saves the record and returns
    # the values you passed in. On SQLite the return value does not include
    # defaults, so read the record back when you need every field.

    task1 = await db.express.create(
        "Task",
        {
            "id": "task-1",
            "title": "Learn DataFlow",
            "description": "Complete the textbook tutorial",
            "priority": 1,
        },
    )

    assert task1["id"] == "task-1"
    assert task1["title"] == "Learn DataFlow"
    print(f"Created: {task1}")

    # Create more records
    task2 = await db.express.create(
        "Task",
        {
            "id": "task-2",
            "title": "Build ML Pipeline",
            "description": "Use TrainingPipeline engine",
            "priority": 2,
        },
    )
    task3 = await db.express.create(
        "Task",
        {
            "id": "task-3",
            "title": "Deploy with Nexus",
            "description": "Multi-channel deployment",
            "priority": 3,
        },
    )

    # ── 2. READ — fetch a single record by id ──────────────────────
    # express.read(model_name, id) returns the record or None.

    fetched = await db.express.read("Task", task1["id"])

    assert fetched is not None, "Record found by id"
    assert fetched["title"] == "Learn DataFlow"
    assert fetched["id"] == task1["id"]

    # SQLite has no true/false type. It stores False as 0 and True as 1.
    assert fetched["done"] == 0, "Default value (False) applied"
    print(f"Read: {fetched}")

    # ── 3. UPDATE — modify an existing record ───────────────────────
    # express.update(model_name, id, fields_dict) returns updated record.

    updated = await db.express.update(
        "Task",
        task1["id"],
        {"done": True, "priority": 0},
    )

    assert updated["done"] == 1, "Field updated (True is stored as 1)"
    assert updated["title"] == "Learn DataFlow", "Other fields unchanged"
    assert updated["priority"] == 0, "Priority updated"
    print(f"Updated: {updated}")

    # Verify the update persisted
    refetched = await db.express.read("Task", task1["id"])
    assert refetched["done"] == 1

    # ── 4. DELETE — remove a record ─────────────────────────────────
    # express.delete(model_name, id) returns True on success.
    # To confirm that a record is gone, read it: the result is None.

    deleted = await db.express.delete("Task", task3["id"])
    assert deleted is True, "Delete returns True"

    # Verify deletion
    gone = await db.express.read("Task", task3["id"])
    assert gone is None, "Deleted record returns None on read"

    # ── 5. LIST — fetch multiple records ────────────────────────────
    # express.list(model_name) returns up to 100 records by default.
    # Supports filter, order_by, limit, offset.

    all_tasks = await db.express.list("Task")
    assert len(all_tasks) == 2, "Two tasks remain after delete"

    # List with ordering. Pass field names in a list.
    ordered = await db.express.list("Task", order_by=["priority"])
    assert [t["id"] for t in ordered] == ["task-1", "task-2"]
    print(f"Listed {len(ordered)} tasks")

    # ── 6. COUNT — count records ────────────────────────────────────

    count = await db.express.count("Task")
    assert count == 2, "Two records in total"

    # ── Cleanup ─────────────────────────────────────────────────────
    await db.close_async()


asyncio.run(main())

tmp_dir.cleanup()

print("PASS: 01-dataflow/02_express_crud")
