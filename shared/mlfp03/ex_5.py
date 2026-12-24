# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
Shared infrastructure for MLFP03 Exercise 5 — Class Imbalance & Calibration.

Contains: Singapore credit scoring data loader, Kailash PreprocessingPipeline
wiring, cost-matrix constants, metric helpers, reliability-diagram helpers,
and an OUTPUT_DIR convention for every technique file to write visual proof
to the same place.

Technique-specific code (SMOTE call, focal loss gradient, Platt/Isotonic
model wiring) does NOT belong here — it lives in the per-technique files,
and in ex_5_recipes_N.py (the recipes of Exercise 5.N) for later files that
need a result nobody saved yet.
"""
from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from kailash_ml.interop import to_sklearn_input

from shared.data_loader import MLFPDataLoader
from shared.kailash_helpers import split_then_preprocess

# ════════════════════════════════════════════════════════════════════════
# OUTPUT DIRECTORY — every technique writes visual proof to the same place
# ════════════════════════════════════════════════════════════════════════

OUTPUT_DIR = Path("outputs") / "ex5_imbalance"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ════════════════════════════════════════════════════════════════════════
# BUSINESS CONTEXT — Singapore retail bank credit scoring
# ════════════════════════════════════════════════════════════════════════
# These constants drive every technique file. They are ILLUSTRATIVE round
# numbers for an unsecured personal-loan book, not figures from any bank:
#
#   FN (approve someone who defaults)  ≈ S$10,000 charged-off principal
#   FP (decline someone who would repay) ≈ S$1,500 forgone net interest
#        margin over the life of the loan (plus the lost relationship)
#
# A ~7:1 ratio puts the Bayes-optimal threshold t* = FP / (FP + FN) ≈ 0.13,
# close to the default rate — so the threshold genuinely matters. (A much
# cheaper FP, e.g. S$100, would make "decline almost everyone" optimal and
# no model could beat that trivial policy — check your cost numbers before
# you trust any threshold.)


@dataclass(frozen=True)
class CostMatrix:
    """Dollar cost of each confusion-matrix cell.

    fn = cost of missing a default (charge-off loss)
    fp = cost of a false decline (forgone interest margin + relationship)
    """

    fn: float = 10_000.0
    fp: float = 1_500.0

    @property
    def optimal_threshold(self) -> float:
        """Bayes-optimal threshold t* = fp / (fp + fn).

        Valid only for CALIBRATED probabilities from an UNWEIGHTED loss —
        a class-weighted model has already shifted its scores.
        """
        return self.fp / (self.fp + self.fn)

    def total_cost(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        cm = confusion_matrix(y_true, y_pred)
        tn, fp, fn, tp = cm.ravel()
        return float(fp * self.fp + fn * self.fn)


DEFAULT_COSTS = CostMatrix(fn=10_000.0, fp=1_500.0)

# Annual application volume for ROI projections (illustrative).
ANNUAL_APPLICATIONS = 100_000


# ════════════════════════════════════════════════════════════════════════
# DATA LOADING — Singapore credit scoring dataset
# ════════════════════════════════════════════════════════════════════════
# The dataset is loaded through the MLFPDataLoader so it works identically
# on your computer (data/ folder) and in Colab (download from GitHub).

# Columns that MUST NOT be model inputs (Lesson 3.1 leakage rule):
#   customer_id              — a row identifier, not a property of the applicant
#   future_default_indicator — recorded AFTER the loan outcome is known; it
#                              agrees with ``default`` on ~99% of rows, so a
#                              model that sees it "predicts" default by
#                              reading the answer (Exercise 4 screens for it).
CREDIT_NON_FEATURE_COLUMNS: tuple[str, ...] = ("customer_id", "future_default_indicator")


def load_credit_splits(
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Load the SG credit scoring dataset and return (X_train, y_train, X_test, y_test, pos_rate).

    Holds out a stratified 20% test split FIRST, then fits kailash-ml's
    PreprocessingPipeline on the training rows only, so every technique file
    gets the same leak-free preprocessing. Returns numpy arrays ready for
    sklearn-style fit.
    """
    loader = MLFPDataLoader()
    credit = loader.load("mlfp02", "sg_credit_scoring.parquet").drop(
        CREDIT_NON_FEATURE_COLUMNS
    )

    # Split FIRST, then fit imputation/encoding on the training rows only:
    # PreprocessingPipeline.setup() on the whole frame would fit them on the
    # test rows too (it splits only after fitting).
    result = split_then_preprocess(
        credit,
        target="default",
        test_size=0.2,
        seed=seed,
        normalize=False,
        categorical_encoding="ordinal",
    )

    feature_cols = [c for c in result.train_data.columns if c != "default"]
    X_train, y_train, _ = to_sklearn_input(
        result.train_data,
        feature_columns=feature_cols,
        target_column="default",
    )
    X_test, y_test, _ = to_sklearn_input(
        result.test_data,
        feature_columns=feature_cols,
        target_column="default",
    )
    pos_rate = float(y_train.mean())
    global _split_in_use  # saved probabilities belong to this split
    _split_in_use = (X_train, y_train, X_test, y_test, pos_rate)
    return _split_in_use


# ════════════════════════════════════════════════════════════════════════
# METRIC HELPERS — complete taxonomy in one call
# ════════════════════════════════════════════════════════════════════════


def metrics_row(
    name: str,
    y_true: np.ndarray,
    y_proba: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute a full metrics row for a given strategy name + probabilities.

    Returns a dict compatible with polars DataFrame construction so every
    technique file can build comparison tables with identical column shapes.
    """
    y_pred = (y_proba >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    return {
        "strategy": name,
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision),
        "recall": float(recall),
        "specificity": float(specificity),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "auc_roc": float(roc_auc_score(y_true, y_proba)),
        "auc_pr": float(average_precision_score(y_true, y_proba)),
        "brier": float(brier_score_loss(y_true, y_proba)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def print_metrics_table(rows: list[dict[str, Any]], title: str) -> None:
    """Print a comparison table across strategies."""
    print(f"\n{'=' * 70}")
    print(f"  {title}")
    print(f"{'=' * 70}")
    print(
        f"{'Strategy':<22} {'AUC-PR':>8} {'Brier':>8} {'F1':>8} "
        f"{'Precision':>10} {'Recall':>8}"
    )
    print("─" * 70)
    for r in rows:
        print(
            f"{r['strategy']:<22} {r['auc_pr']:>8.4f} {r['brier']:>8.4f} "
            f"{r['f1']:>8.4f} {r['precision']:>10.4f} {r['recall']:>8.4f}"
        )


def rows_to_dataframe(rows: list[dict[str, Any]]) -> pl.DataFrame:
    """Convert metrics rows to a polars DataFrame (for persistence / plots)."""
    return pl.DataFrame(rows)


# ════════════════════════════════════════════════════════════════════════
# RELIABILITY DIAGRAM DATA (calibration curve, binned)
# ════════════════════════════════════════════════════════════════════════


def reliability_bins(
    y_true: np.ndarray, y_proba: np.ndarray, n_bins: int = 10
) -> pl.DataFrame:
    """Compute a binned reliability diagram as a polars DataFrame.

    Columns: bin_lower, bin_upper, mean_pred, empirical_rate, count, gap
    """
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (y_proba >= lo) & (y_proba < hi if i < n_bins - 1 else y_proba <= hi)
        count = int(mask.sum())
        if count == 0:
            continue
        mean_pred = float(y_proba[mask].mean())
        empirical = float(y_true[mask].mean())
        rows.append(
            {
                "bin_lower": float(lo),
                "bin_upper": float(hi),
                "mean_pred": mean_pred,
                "empirical_rate": empirical,
                "count": count,
                "gap": float(abs(mean_pred - empirical)),
            }
        )
    return pl.DataFrame(rows)


def print_reliability(name: str, bins: pl.DataFrame) -> None:
    print(f"\n  Reliability bins — {name}")
    print(f"  {'mean_pred':>10} {'empirical':>10} {'|gap|':>8} {'n':>6}")
    print("  " + "─" * 38)
    for row in bins.iter_rows(named=True):
        print(
            f"  {row['mean_pred']:>10.3f} {row['empirical_rate']:>10.3f} "
            f"{row['gap']:>8.3f} {row['count']:>6}"
        )


# ════════════════════════════════════════════════════════════════════════
# BUSINESS ROI CALCULATOR
# ════════════════════════════════════════════════════════════════════════


def annual_roi(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    threshold: float,
    costs: CostMatrix = DEFAULT_COSTS,
    annual_volume: int = ANNUAL_APPLICATIONS,
) -> dict[str, float]:
    """Project test-set confusion matrix onto an annual volume.

    Returns a dict with caught_defaults, missed_defaults, false_alarms,
    model_cost, no_model_cost, annual_savings — all in dollars.
    """
    y_pred = (y_proba >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    pos_rate = float(y_true.mean())
    scale = annual_volume / len(y_true)
    annual_fn = fn * scale
    annual_fp = fp * scale
    annual_tp = tp * scale
    n_defaults_annual = pos_rate * annual_volume
    model_cost = annual_fn * costs.fn + annual_fp * costs.fp
    no_model_cost = n_defaults_annual * costs.fn
    return {
        "threshold": float(threshold),
        "defaults_caught": float(annual_tp),
        "defaults_missed": float(annual_fn),
        "false_alarms": float(annual_fp),
        "model_cost_usd": float(model_cost),
        "no_model_cost_usd": float(no_model_cost),
        "annual_savings_usd": float(no_model_cost - model_cost),
        "annual_volume": int(annual_volume),
    }


def print_roi(name: str, roi: dict[str, float]) -> None:
    print(f"\n  ROI — {name}")
    print(f"    Threshold:          {roi['threshold']:.4f}")
    print(f"    Defaults caught:    {roi['defaults_caught']:>12,.0f}")
    print(f"    Defaults missed:    {roi['defaults_missed']:>12,.0f}")
    print(f"    False alarms:       {roi['false_alarms']:>12,.0f}")
    print(f"    Model cost:        S${roi['model_cost_usd']:>12,.0f}")
    print(f"    No-model cost:     S${roi['no_model_cost_usd']:>12,.0f}")
    print(f"    Annual savings:    S${roi['annual_savings_usd']:>12,.0f}")


# ════════════════════════════════════════════════════════════════════════
# PERSISTENCE — shared parquet of per-strategy probabilities
# ════════════════════════════════════════════════════════════════════════
# Each technique file writes its y_proba vector to a parquet under
# OUTPUT_DIR so that later technique files (threshold opt, calibration,
# final comparison) can read them without re-training. If a vector is not
# there (a new Colab machine starts empty), or does not belong to the data
# in use, load_strategy_proba trains that strategy with the same settings
# and seed, and saves it.

PROBA_STORE = OUTPUT_DIR / "strategy_probabilities.parquet"

# Raise this number when a file in Exercise 5 changes how it trains a saved
# strategy. Probabilities saved with the old settings are then not reused.
RECIPE_VERSION = 1

# A recipe takes (X_train, y_train, X_test) and returns P(default) on X_test.
Recipe = Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]

# strategy name -> (the file that normally saves it, its recipe). Filled by
# the ex_5_recipes_N.py files; each exercise imports those of earlier files.
RECIPES: dict[str, tuple[str, Recipe]] = {}

_split_in_use: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float] | None = None


def _current_split() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """The split the exercise loaded, or the standard one if it loaded none."""
    return load_credit_splits() if _split_in_use is None else _split_in_use


def _fingerprint(name: str) -> str:
    """A short code for what the saved probabilities were made with.

    It changes with the strategy name, RECIPE_VERSION, DEFAULT_COSTS (one
    strategy trains on them) and the split. It cannot see any other training
    setting: raise RECIPE_VERSION when you change one.
    """
    digest = hashlib.sha256(f"{name} v{RECIPE_VERSION} {DEFAULT_COSTS}".encode())
    for part in _current_split()[:4]:
        digest.update(f"{part.dtype} {part.shape}".encode())
        digest.update(part.tobytes())
    return digest.hexdigest()[:16]


def _read_store() -> pl.DataFrame:
    if not PROBA_STORE.exists():
        return pl.DataFrame(
            schema={"strategy": pl.String, "y_proba": pl.Float64, "fingerprint": pl.String}
        )
    store = pl.read_parquet(PROBA_STORE)
    if "fingerprint" not in store.columns:
        store = store.with_columns(pl.lit("").alias("fingerprint"))
    return store


def _why_unusable(name: str, saved: pl.DataFrame) -> str | None:
    """Say why the saved rows of a strategy cannot be used, or return None."""
    n_test = len(_current_split()[3])
    if saved.height != n_test:
        return f"{saved.height} rows are saved, but the test split has {n_test}"
    if not saved["y_proba"].is_between(0, 1).fill_null(False).all():
        return "some saved values are not probabilities"
    if (saved["fingerprint"] != _fingerprint(name)).any():
        return "they were saved for other data or other training settings"
    return None


def save_strategy_proba(name: str, y_proba: np.ndarray) -> None:
    """Upsert a strategy's probability vector into the shared parquet store."""
    new = pl.DataFrame({"y_proba": np.asarray(y_proba, dtype=np.float64)}).select(
        pl.lit(name).alias("strategy"),
        "y_proba",
        pl.lit(_fingerprint(name)).alias("fingerprint"),
    )
    others = _read_store().filter(pl.col("strategy") != name)
    pl.concat([others, new]).write_parquet(PROBA_STORE)


def load_strategy_proba(name: str) -> np.ndarray:
    """Return a strategy's saved probabilities; train and save them if needed."""
    saved = _read_store().filter(pl.col("strategy") == name)
    problem = _why_unusable(name, saved)
    if problem is None:
        return saved["y_proba"].to_numpy()

    if name not in RECIPES:
        reason = "not found" if saved.is_empty() else f"cannot be used: {problem}"
        raise KeyError(f"Strategy {name!r} in {PROBA_STORE}: {reason}")
    source, recipe = RECIPES[name]
    if saved.is_empty():
        print(
            f"Not found: the {name!r} probabilities that Exercise {source} saves. "
            "Training that model now so this notebook works on its own."
        )
    else:
        print(
            f"Not used: the saved {name!r} probabilities of Exercise {source}, "
            f"because {problem}. Training that model again now."
        )
    X_train, y_train, X_test, _, _ = _current_split()
    y_proba = np.asarray(recipe(X_train, y_train, X_test), dtype=np.float64)
    save_strategy_proba(name, y_proba)
    return y_proba


def list_saved_strategies() -> list[str]:
    return _read_store()["strategy"].unique().to_list()
