# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
# ════════════════════════════════════════════════════════════════════════
# Kailash SDK Textbook — DataFlow / List with Filters
# ════════════════════════════════════════════════════════════════════════
# OBJECTIVE: Query records using filters, ordering, limit, and offset
# LEVEL: Basic
# PARITY: Full — Rust uses FilterCondition builder; Python uses dict filters
# VALIDATES: express.list() with filter, order_by, limit, offset;
#            express.count() with filter
#
# Run: uv run python textbook/python/01-dataflow/03_list_filters.py
# ════════════════════════════════════════════════════════════════════════
"""

from __future__ import annotations

import asyncio
import os
import tempfile

from dataflow import DataFlow

# ── Setup ───────────────────────────────────────────────────────────

tmp_dir = tempfile.TemporaryDirectory()
db_path = os.path.join(tmp_dir.name, "textbook_dataflow_03.db")
db = DataFlow(database_url=f"sqlite:///{db_path}")


@db.model
class Employee:
    id: str
    name: str
    department: str
    salary: float
    active: bool = True


async def main():
    await db.initialize()

    # Seed data
    employees = [
        {"name": "Alice", "department": "Engineering", "salary": 95000.0},
        {"name": "Bob", "department": "Engineering", "salary": 85000.0},
        {"name": "Carol", "department": "Marketing", "salary": 78000.0},
        {"name": "Dave", "department": "Marketing", "salary": 72000.0},
        {"name": "Eve", "department": "Engineering", "salary": 110000.0},
        {"name": "Frank", "department": "Sales", "salary": 68000.0, "active": False},
    ]
    for number, emp in enumerate(employees, start=1):
        await db.express.create("Employee", {"id": f"emp-{number}", **emp})

    # ── 1. List all ─────────────────────────────────────────────────

    all_emps = await db.express.list("Employee")
    assert len(all_emps) == 6, "Six employees created"

    # ── 2. Filter by exact value ────────────────────────────────────
    # Pass filter as a dict: {field: value}

    engineers = await db.express.list("Employee", filter={"department": "Engineering"})
    assert len(engineers) == 3, "Three engineers"

    active_only = await db.express.list("Employee", filter={"active": True})
    assert len(active_only) == 5, "Five active employees"

    # Use an operator for other comparisons: {field: {operator: value}}
    # $gt, $gte, $lt, $lte, $ne and $in are the common ones.
    well_paid = await db.express.list("Employee", filter={"salary": {"$gte": 85000.0}})
    assert len(well_paid) == 3, "Alice, Bob and Eve"

    # ── 3. Order by field ───────────────────────────────────────────
    # Pass field names in a list. Put "-" in front for highest first.
    # A plain string such as order_by="salary" does not sort the rows,
    # and it gives no error, so always use a list.

    by_salary = await db.express.list("Employee", order_by=["salary"])
    salaries = [e["salary"] for e in by_salary]
    assert salaries == sorted(salaries), "Ordered by salary ascending"

    highest_first = await db.express.list("Employee", order_by=["-salary"])
    assert highest_first[0]["name"] == "Eve", "Highest salary comes first"

    # ── 4. Limit and offset (pagination) ────────────────────────────

    page1 = await db.express.list("Employee", order_by=["name"], limit=2, offset=0)
    assert len(page1) == 2, "Page 1: 2 records"

    page2 = await db.express.list("Employee", order_by=["name"], limit=2, offset=2)
    assert len(page2) == 2, "Page 2: 2 records"

    # Sorting by the same field keeps the pages in step: no overlap
    assert [e["name"] for e in page1] == ["Alice", "Bob"]
    assert [e["name"] for e in page2] == ["Carol", "Dave"]

    # ── 5. Count with a filter ──────────────────────────────────────

    eng_count = await db.express.count("Employee", filter={"department": "Engineering"})
    assert eng_count == 3

    total = await db.express.count("Employee")
    assert total == 6

    # ── 6. Combined: filter + order + limit ─────────────────────────

    top_engineers = await db.express.list(
        "Employee",
        filter={"department": "Engineering"},
        order_by=["-salary"],
        limit=2,
    )
    assert [e["name"] for e in top_engineers] == ["Eve", "Alice"]
    print(f"Top 2 engineers by salary: {[e['name'] for e in top_engineers]}")

    # ── Cleanup ─────────────────────────────────────────────────────
    await db.close_async()


asyncio.run(main())

tmp_dir.cleanup()

print("PASS: 01-dataflow/03_list_filters")
