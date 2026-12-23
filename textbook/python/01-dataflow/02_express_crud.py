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


# There are two ways to handle ids:
#   - Declare "id: str" (Task below) and give every record an id yourself.
#     Use readable ids such as "task-1", or str(uuid.uuid4()) in a real app.
#     Do not forget it: without an id, the record is still saved, with id None.
#   - Declare no id field (Note below) and the database assigns 1, 2, 3...
# Section 7 shows both cases.


@db.model
class Task:
    id: str
    title: str
    description: str
    priority: int
    done: bool = False


@db.model
class Note:
    text: str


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
    # On SQLite it also returns True when no record has that id, so True does
    # not prove that anything was deleted. If that matters, read the record
    # first. After a delete, read() returns None.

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

    # ── 7. Edge case: leaving the id out ────────────────────────────
    # Task declares "id: str". Nothing stops you from leaving the id out,
    # but the saved record has no id, so you cannot read it by id later.

    await db.express.create(
        "Task", {"title": "No id", "description": "Oops", "priority": 9}
    )
    no_id = await db.express.list("Task", filter={"title": "No id"})
    assert no_id[0]["id"] is None, "Saved without an id"

    # Note declares no id field, so the database assigns a number.
    # create() does not return that number on SQLite. List to see it.
    await db.express.create("Note", {"text": "First note"})
    notes = await db.express.list("Note")
    assert notes[0]["id"] == 1, "Id assigned by the database"
    print(f"Task without an id: {no_id[0]['id']}, first Note id: {notes[0]['id']}")

    # ── Cleanup ─────────────────────────────────────────────────────
    await db.close_async()


asyncio.run(main())

tmp_dir.cleanup()

print("PASS: 01-dataflow/02_express_crud")
