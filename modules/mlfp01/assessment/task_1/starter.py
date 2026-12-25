# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
MLFP01 — Assessment Task 1: Chilled Delivery Log

Implement `clean_deliveries()`. problem.md holds the data contract: which records
count and what the output must contain. It does not list the problems in the log.
Finding them is part of the task.

Your function is graded on the full log AND on an unseen extract from the same
depots, so it must apply rules. It must not remember particular rows.

    python starter.py               # (you) run your function on the full log
"""
from __future__ import annotations

import polars as pl

from shared import MLFPDataLoader


def clean_deliveries(raw: pl.DataFrame) -> pl.DataFrame:
    """Return the deliveries in `raw`, cleaned to the data contract.

    Args:
        raw: a delivery log with the same 13 columns and dtypes as
            chilled_deliveries.parquet. Do not modify it in place.

    Returns:
        One row per delivery whose latest record is usable, with the 15
        columns that problem.md lists.
    """
    raise NotImplementedError("Implement clean_deliveries() — see problem.md")


if __name__ == "__main__":
    log = MLFPDataLoader().load("mlfp01", "chilled_deliveries.parquet")
    print(f"Raw log: {log.shape}")
    cleaned = clean_deliveries(log)
    print(f"Cleaned: {cleaned.shape}")
    print(cleaned.head())
