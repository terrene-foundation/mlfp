# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
MLFP01 — Assessment Task 5: From Clean Trips to Model Inputs and Charts

Implement fit_preprocessor(), prepare_bookings() and make_charts(). problem.md
defines what each must return. The grader supplies its own clean trips and
keeps the bookings back, so derive everything from the frames you receive.

    python starter.py               # try your functions locally
"""
from __future__ import annotations

from datetime import datetime

import plotly.express as px
import polars as pl

from kailash_ml import ModelVisualizer, PreprocessingPipeline
from shared import MLFPDataLoader

BOOKING_COLUMNS = [
    "trip_id",
    "pickup_datetime",
    "pickup_zone",
    "dropoff_zone",
    "distance_km",
    "passengers",
    "payment_type",
    "pickup_latitude",
    "pickup_longitude",
]


# ── Part A ───────────────────────────────────────────────────────────────
def fit_preprocessor(train: pl.DataFrame) -> object:
    """Learn the preprocessing rules from the completed training trips only."""
    raise NotImplementedError("Implement fit_preprocessor() — see problem.md")


def prepare_bookings(fitted: object, bookings: pl.DataFrame) -> pl.DataFrame:
    """Apply the learned rules to new bookings (BOOKING_COLUMNS only)."""
    raise NotImplementedError("Implement prepare_bookings() — see problem.md")


# ── Part B ───────────────────────────────────────────────────────────────
def make_charts(trips: pl.DataFrame) -> dict:
    """Return {"figures": {four keys -> Plotly figure}, "findings": {...}}."""
    raise NotImplementedError("Implement make_charts() — see problem.md")


# ── Clean trips for your local runs (given; you do not need to change it) ─
def clean_trips(raw: pl.DataFrame) -> pl.DataFrame:
    """Clean the taxi log with the rules from Exercise 1.8."""
    lat, lng = pl.col("pickup_latitude"), pl.col("pickup_longitude")
    swapped = lat.is_between(103.60, 104.05) & lng.is_between(1.15, 1.47)
    payment = pl.col("payment_type").str.to_lowercase()
    trips = raw.with_columns(
        pl.col("pickup_datetime", "dropoff_datetime").str.to_datetime(
            "%Y-%m-%d %H:%M:%S"
        ),
        pl.when(swapped).then(lng).otherwise(lat).alias("pickup_latitude"),
        pl.when(swapped).then(lat).otherwise(lng).alias("pickup_longitude"),
        pl.when(payment.str.contains("grab"))
        .then(pl.lit("Grab"))
        .when(payment.str.contains("nets"))
        .then(pl.lit("NETS"))
        .when(payment.str.contains("cash"))
        .then(pl.lit("Cash"))
        .otherwise(pl.lit("Card"))
        .alias("payment_type"),
        pl.col("tip_sgd").fill_null(0.0),
        pl.col("pickup_zone", "dropoff_zone").fill_null("Unknown"),
    )
    duration = pl.col("dropoff_datetime") - pl.col("pickup_datetime")
    trips = trips.with_columns(
        (duration.dt.total_seconds() / 60).alias("trip_duration_min")
    ).with_columns(
        (pl.col("distance_km") / (pl.col("trip_duration_min") / 60)).alias(
            "avg_speed_kmh"
        )
    )
    trips = trips.filter(
        lat.is_between(1.15, 1.47),
        lng.is_between(103.60, 104.05),
        pl.col("fare_sgd") > 0,
        pl.col("passengers") >= 1,
        pl.col("pickup_datetime") < datetime(2025, 1, 1),
        pl.col("avg_speed_kmh").is_between(2, 120),
    )
    return trips.filter(pl.col("trip_id").is_unique())


if __name__ == "__main__":
    trips = clean_trips(MLFPDataLoader().load("mlfp01", "sg_taxi_trips.parquet"))

    # A local train / held-back split, like the grader's.
    held_back = pl.col("trip_id").hash(1) % 5 == 0
    train, test = trips.filter(~held_back), trips.filter(held_back)
    fitted = fit_preprocessor(train)
    inputs = prepare_bookings(fitted, test.select(BOOKING_COLUMNS))
    print(f"Model inputs: {inputs.shape}")

    result = make_charts(trips)
    print(result["findings"])
    _ = (px, ModelVisualizer, PreprocessingPipeline)  # imported for your use
