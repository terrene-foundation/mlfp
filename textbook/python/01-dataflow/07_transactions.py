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


# Money is stored in whole cents, as an int. A float cannot store most amounts
# exactly, so sums go wrong and a correct transfer may be refused.
assert 0.1 + 0.2 != 0.3, "Floats are not exact"


@db.model
class Account:
    id: str
    owner: str
    balance_cents: int
    currency: str = "SGD"


assert asyncio.run(db.initialize()), "DataFlow initialization should succeed"

# Seed data
sync = db.express_sync
for account_id, owner, cents, currency in [
    ("alice", "Alice", 100_000, "SGD"),  # 1,000.00 Singapore dollars
    ("bob", "Bob", 50_000, "SGD"),
    ("dana", "Dana", 0, "USD"),
]:
    sync.create(
        "Account",
        {
            "id": account_id,
            "owner": owner,
            "balance_cents": cents,
            "currency": currency,
        },
    )


def balance(account_id: str) -> int:
    """Read a balance, in cents, from the database.

    Express remembers what it read for one hour by default. A transaction
    does not clear that cache, so a normal read could return an old balance.
    cache_ttl=0 skips the cache and reads the real value.
    """
    return sync.read("Account", account_id, cache_ttl=0)["balance_cents"]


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

# Both statements also name the currency. 5 US dollars are not 5 Singapore
# dollars, so an account in another currency must not match.

DEBIT = (
    "UPDATE accounts SET balance_cents = balance_cents - ? "
    "WHERE id = ? AND currency = ? AND balance_cents >= ?"
)
# 9223372036854775807 is the largest whole number SQLite can store. Above it,
# SQLite can switch to a float, which loses cents. So a credit that does not
# fit must match no row.
CREDIT = (
    "UPDATE accounts SET balance_cents = balance_cents + ? "
    "WHERE id = ? AND currency = ? AND balance_cents <= 9223372036854775807 - ?"
)


def change_one(
    tx: SyncTransactionScope, sql: str, params: list[object], problem: str
) -> None:
    """Run an UPDATE and raise ValueError unless it changed exactly one row.

    An UPDATE that matches no row is not an error for the database. Without
    this check, a transfer to an account that does not exist would take the
    sender's money and still commit.
    """
    # On SQLite, execute_raw() returns a cursor; rowcount is the number of
    # rows changed. (PostgreSQL returns text such as "UPDATE 1" instead.)
    if tx.execute_raw(sql, params).rowcount != 1:
        raise ValueError(problem)


with manager.begin() as tx:
    assert isinstance(tx, SyncTransactionScope)
    assert tx.status == "active"
    assert tx.isolation_level == "READ COMMITTED", "Default isolation"

    change_one(tx, DEBIT, [20_000, "alice", "SGD", 20_000], "Debit failed")
    change_one(tx, CREDIT, [20_000, "bob", "SGD", 20_000], "Credit failed")

# The block ended normally, so both changes were saved
assert tx.status == "committed"
assert balance("alice") == 80_000
assert balance("bob") == 70_000
print(f"Committed {tx.id}: alice={balance('alice')}, bob={balance('bob')} cents")

# ── 3. ROLLBACK — an exception undoes everything ────────────────────
# If an exception leaves the block, the database undoes every change made
# in it. The exception then continues, so you can handle it.


def transfer(
    source: str, target: str, amount_cents: int, currency: str = "SGD"
) -> None:
    """Move money between two accounts in one currency, or change nothing."""
    # A negative amount would move money the wrong way
    if type(amount_cents) is not int or amount_cents <= 0:
        raise ValueError("Amount must be a whole number of cents above 0")

    with manager.begin() as tx:
        # No row matches if the account is unknown, has too little money, or
        # uses another currency
        change_one(
            tx,
            DEBIT,
            [amount_cents, source, currency, amount_cents],
            "Cannot debit the sender",
        )
        change_one(
            tx,
            CREDIT,
            [amount_cents, target, currency, amount_cents],
            "Cannot credit the recipient",
        )


def assert_rejected(source: str, target: str, amount_cents, reason: str) -> None:
    """Check that a transfer fails for this reason and changes no balance."""
    names = ("alice", "bob", "dana")
    before = [balance(name) for name in names]
    message = "no error"
    try:
        transfer(source, target, amount_cents)
    except ValueError as e:
        message = str(e)
    assert [balance(name) for name in names] == before, "A balance changed"
    assert message == reason


# Alice is debited first, but "carol" has no account. The credit changes no
# row, so transfer() raises, and the rollback gives Alice her money back.
assert_rejected("alice", "carol", 2_500, "Cannot credit the recipient")

# Dana's account is in US dollars, so the credit matches no row either
assert_rejected("alice", "dana", 2_500, "Cannot credit the recipient")

# Alice does not have this much money
assert_rejected("alice", "bob", 999_900, "Cannot debit the sender")

# A credit that does not fit is refused, and no cents are lost
huge = 9_223_372_036_854_775_807
try:
    with manager.begin() as tx:
        change_one(tx, CREDIT, [huge, "bob", "SGD", huge], "Too large")
except ValueError as e:
    assert str(e) == "Too large"
else:
    raise AssertionError("A balance that is too large was accepted")
assert balance("bob") == 70_000

# These are refused before a transaction starts
for bad_amount in (0, -5_000, 25.5):
    assert_rejected(
        "alice", "bob", bad_amount, "Amount must be a whole number of cents above 0"
    )

assert balance("alice") == 80_000
assert balance("bob") == 70_000
print("Rolled back: no balance changed")

# ── 4. ISOLATION LEVELS ─────────────────────────────────────────────
# The isolation level sets how much a transaction is affected by others
# running at the same time. PostgreSQL supports "READ COMMITTED",
# "REPEATABLE READ" and "SERIALIZABLE" (the strictest).
# SQLite accepts the argument but ignores it: it allows one writer at a
# time, so its transactions are always serializable.

with manager.begin(isolation_level="SERIALIZABLE") as tx:
    assert tx.isolation_level == "SERIALIZABLE"
    change_one(tx, DEBIT, [10_000, "bob", "SGD", 10_000], "Debit failed")
    change_one(tx, CREDIT, [10_000, "alice", "SGD", 10_000], "Credit failed")

assert tx.status == "committed"
assert balance("alice") == 90_000
assert balance("bob") == 60_000
print("SERIALIZABLE transaction committed")

# ── 5. SAVEPOINT — undo part of a transaction ───────────────────────
# A savepoint marks a place you can return to. Changes made before the
# savepoint are kept. Do not open a second begin() block inside the first.
# It uses a new connection, and SQLite allows one writer at a time. If both
# blocks write, the inner one fails after about 5 seconds with
# "OperationalError: database is locked".

with manager.begin() as tx:
    change_one(tx, CREDIT, [5_000, "alice", "SGD", 5_000], "Credit failed")

    tx.execute_raw("SAVEPOINT before_bonus")
    # A mistake: far too much money
    change_one(tx, CREDIT, [100_000_000, "bob", "SGD", 100_000_000], "Credit failed")
    tx.execute_raw("ROLLBACK TO SAVEPOINT before_bonus")

    change_one(tx, CREDIT, [2_500, "bob", "SGD", 2_500], "Credit failed")

assert balance("alice") == 95_000, "Change before the savepoint is kept"
assert balance("bob") == 62_500, "Only the correct bonus is saved"
print("Savepoint: the mistake was undone, the rest was committed")

# ── 6. STATS — counting transactions ────────────────────────────────
# db.transactions.get_stats() counts transactions from both managers.

stats = db.transactions.get_stats()
assert stats == {
    "total_started": 7,
    "total_committed": 3,
    "total_rolled_back": 4,
}
print(f"Stats: {stats}")

# ── 7. Edge case: using a scope after its block ─────────────────────
# The connection is given back when the block ends. Using the old scope
# raises an error instead of quietly running outside a transaction.

try:
    tx.execute_raw(CREDIT, [100, "alice", "SGD", 100])
    assert False, "Should have raised RuntimeError"
except RuntimeError as e:
    assert "outside the transaction body" in str(e)
    print("Late execute_raw() call rejected")

assert balance("alice") == 95_000

# ── Cleanup ─────────────────────────────────────────────────────────

db.close()
tmp_dir.cleanup()

print("PASS: 01-dataflow/07_transactions")
