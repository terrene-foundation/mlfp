# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
# ════════════════════════════════════════════════════════════════════════
# Kailash SDK Textbook — DataFlow / Transaction Management
# ════════════════════════════════════════════════════════════════════════
# OBJECTIVE: Use transaction management for atomic operations with
#            commit, rollback, and isolation level control
# LEVEL: Advanced
# PARITY: Full — Rust has DataFlowTransaction with RAII rollback
# VALIDATES: db.transactions_sync.begin(), execute_raw(), commit/rollback
#            semantics, isolation_level, SAVEPOINT, db.transactions.get_stats()
#
# Run: uv run python textbook/python/01-dataflow/07_transactions.py
# ════════════════════════════════════════════════════════════════════════
"""

from __future__ import annotations

import asyncio
import os
import tempfile

from dataflow import DataFlow
from dataflow.features.transactions import (
    SyncTransactionManager,
    SyncTransactionScope,
    TransactionManager,
)

# ── Setup ───────────────────────────────────────────────────────────

tmp_dir = tempfile.TemporaryDirectory()
db_path = os.path.join(tmp_dir.name, "textbook_dataflow_07.db")
db = DataFlow(database_url=f"sqlite:///{db_path}")


@db.model
class Account:
    id: str
    owner: str
    balance: float
    currency: str = "SGD"


assert asyncio.run(db.initialize()), "DataFlow initialization should succeed"

# Seed data
sync = db.express_sync
sync.create("Account", {"id": "alice", "owner": "Alice", "balance": 1000.0})
sync.create("Account", {"id": "bob", "owner": "Bob", "balance": 500.0})


def balance(account_id: str) -> float:
    """Read a balance from the database.

    Express remembers what it read for one hour by default. A transaction
    does not clear that cache, so a normal read could return an old balance.
    cache_ttl=0 skips the cache and reads the real value.
    """
    return sync.read("Account", account_id, cache_ttl=0)["balance"]


# ── 1. ACCESS — two transaction managers ────────────────────────────
# A transaction groups changes so that all of them happen, or none do.
#
#   db.transactions_sync — use with a plain "with" block. Works with
#                          SQLite and PostgreSQL. This tutorial uses it.
#   db.transactions      — use with "async with". It needs PostgreSQL.

manager = db.transactions_sync
assert isinstance(manager, SyncTransactionManager)
assert isinstance(db.transactions, TransactionManager)
print("Transaction managers accessible via db")

# ── 2. COMMIT — all changes are saved together ──────────────────────
# begin() opens the transaction and yields a scope with:
#   id, isolation_level, status, type, and execute_raw(sql, params)
#
# Run every change through tx.execute_raw(). Calls to db.express use a
# different connection, so they are NOT part of the transaction.
# DataFlow names the table for Account "accounts". SQLite marks each
# value with "?". Never paste values into the SQL text yourself.

DEBIT = "UPDATE accounts SET balance = balance - ? WHERE id = ? AND balance >= ?"
CREDIT = "UPDATE accounts SET balance = balance + ? WHERE id = ?"

with manager.begin() as tx:
    assert isinstance(tx, SyncTransactionScope)
    assert tx.status == "active"
    assert tx.isolation_level == "READ COMMITTED", "Default isolation"

    tx.execute_raw(DEBIT, [200.0, "alice", 200.0])
    tx.execute_raw(CREDIT, [200.0, "bob"])

# The block ended normally, so both changes were saved
assert tx.status == "committed"
assert balance("alice") == 800.0
assert balance("bob") == 700.0
print(f"Committed {tx.id}: alice={balance('alice')}, bob={balance('bob')}")

# ── 3. ROLLBACK — an exception undoes everything ────────────────────
# If an exception leaves the block, the database undoes every change made
# in it. The exception then continues, so you can handle it.


def transfer(source: str, target: str, amount: float) -> None:
    """Move money between two accounts, or change nothing at all."""
    with manager.begin() as tx:
        tx.execute_raw(CREDIT, [amount, target])
        debit = tx.execute_raw(DEBIT, [amount, source, amount])
        # rowcount is the number of rows changed. 0 means the condition
        # "balance >= amount" failed.
        if debit.rowcount == 0:
            raise ValueError("Insufficient funds")


try:
    transfer("alice", "bob", 9999.0)
    assert False, "Should have raised ValueError"
except ValueError as e:
    assert str(e) == "Insufficient funds"

# Bob was credited first, but the rollback took the money back
assert balance("alice") == 800.0
assert balance("bob") == 700.0
print("Rolled back: no balance changed")

# ── 4. ISOLATION LEVELS ─────────────────────────────────────────────
# The isolation level sets how much a transaction is affected by others
# running at the same time. PostgreSQL supports "READ COMMITTED",
# "REPEATABLE READ" and "SERIALIZABLE" (the strictest).
# SQLite accepts the argument but ignores it: it allows one writer at a
# time, so its transactions are always serializable.

with manager.begin(isolation_level="SERIALIZABLE") as tx:
    assert tx.isolation_level == "SERIALIZABLE"
    tx.execute_raw(DEBIT, [100.0, "bob", 100.0])
    tx.execute_raw(CREDIT, [100.0, "alice"])

assert tx.status == "committed"
assert balance("alice") == 900.0
assert balance("bob") == 600.0
print("SERIALIZABLE transaction committed")

# ── 5. SAVEPOINT — undo part of a transaction ───────────────────────
# A savepoint marks a place you can return to. Changes made before the
# savepoint are kept. Do not open a second begin() block inside the first.
# It uses a new connection, and SQLite allows one writer at a time. If both
# blocks write, the inner one fails after about 5 seconds with
# "OperationalError: database is locked".

with manager.begin() as tx:
    tx.execute_raw(CREDIT, [50.0, "alice"])

    tx.execute_raw("SAVEPOINT before_bonus")
    tx.execute_raw(CREDIT, [1_000_000.0, "bob"])  # a mistake
    tx.execute_raw("ROLLBACK TO SAVEPOINT before_bonus")

    tx.execute_raw(CREDIT, [25.0, "bob"])

assert balance("alice") == 950.0, "Change before the savepoint is kept"
assert balance("bob") == 625.0, "Only the correct bonus is saved"
print("Savepoint: the mistake was undone, the rest was committed")

# ── 6. STATS — counting transactions ────────────────────────────────
# db.transactions.get_stats() counts transactions from both managers.

stats = db.transactions.get_stats()
assert stats == {
    "total_started": 4,
    "total_committed": 3,
    "total_rolled_back": 1,
}
print(f"Stats: {stats}")

# ── 7. Edge case: using a scope after its block ─────────────────────
# The connection is given back when the block ends. Using the old scope
# raises an error instead of quietly running outside a transaction.

try:
    tx.execute_raw(CREDIT, [1.0, "alice"])
    assert False, "Should have raised RuntimeError"
except RuntimeError as e:
    assert "outside the transaction body" in str(e)
    print("Late execute_raw() call rejected")

assert balance("alice") == 950.0

# ── Cleanup ─────────────────────────────────────────────────────────

db.close()
tmp_dir.cleanup()

print("PASS: 01-dataflow/07_transactions")
