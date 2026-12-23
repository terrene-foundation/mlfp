# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
Recipes for the MLFP03 Exercise 5 strategies that only 5.5 and 5.6 read back.

Importing this module adds them to ``RECIPES``, so ``load_strategy_proba``
can train a strategy whose saved probabilities are missing. Each recipe
repeats the settings and seed of the file that normally saves it;
tests/test_saved_results.py checks that both give the same numbers.
"""
from __future__ import annotations

import asyncio

import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.model_selection import train_test_split

from shared.mlfp03.ex_5 import (
    DEFAULT_COSTS,
    RECIPES,
    Recipe,
    class_balance_weight,
    lightgbm_proba,
)


def smote_proba(
    X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray
) -> np.ndarray:
    """5.2: LightGBM on SMOTE-resampled training rows."""
    from imblearn.over_sampling import SMOTE

    return lightgbm_proba(*SMOTE(random_state=42).fit_resample(X_train, y_train), X_test)


def cost_matrix_proba(
    X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray
) -> np.ndarray:
    """5.2: LightGBM with each row weighted by what a mistake on it costs."""
    weights = np.where(y_train == 1, DEFAULT_COSTS.fn, DEFAULT_COSTS.fp)
    return lightgbm_proba(X_train, y_train, X_test, sample_weight=weights)


def focal_recipe(gamma: float, alpha: float = 0.5, eps: float = 1e-4) -> Recipe:
    """5.3: LightGBM trained on focal loss with this gamma."""

    def to_proba(z: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-z))

    def gradient(y: np.ndarray, z: np.ndarray) -> np.ndarray:
        p = np.clip(to_proba(z), 1e-7, 1 - 1e-7)
        pos = alpha * (gamma * p * (1 - p) ** gamma * np.log(p) - (1 - p) ** (gamma + 1))
        neg = (1 - alpha) * (p ** (gamma + 1) - gamma * p**gamma * (1 - p) * np.log(1 - p))
        return np.where(y == 1, pos, neg)

    def objective(y: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        hess = (gradient(y, z + eps) - gradient(y, z - eps)) / (2 * eps)
        return gradient(y, z), np.maximum(hess, 1e-6)

    def recipe(
        X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray
    ) -> np.ndarray:
        pos_rate = float(y_train.mean())
        base_margin = float(np.log(pos_rate / (1 - pos_rate)))
        model = lgb.LGBMClassifier(
            n_estimators=300, objective=objective, random_state=42, verbose=-1
        )
        model.fit(X_train, y_train, init_score=np.full(len(y_train), base_margin))
        return to_proba(model.predict(X_test, raw_score=True) + base_margin)

    return recipe


def calibrated_recipe(method: str) -> Recipe:
    """5.5: the class-weighted model, calibrated on 20% held-out training rows."""

    def recipe(
        X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray
    ) -> np.ndarray:
        from kailash_ml import TrainingPipeline

        X_fit, X_cal, y_fit, y_cal = train_test_split(
            X_train, y_train, test_size=0.2, stratify=y_train, random_state=42
        )
        base = lgb.LGBMClassifier(
            n_estimators=300,
            scale_pos_weight=class_balance_weight(y_train),
            random_state=42,
            verbose=-1,
        )
        base.fit(X_fit, y_fit)
        columns = [f"f{i}" for i in range(X_cal.shape[1])]
        calibrated = asyncio.run(
            TrainingPipeline(feature_store=None, registry=None).calibrate(
                base,
                pl.DataFrame(X_cal, schema=columns, orient="row"),
                pl.Series("default", y_cal),
                method=method,
            )
        )
        return calibrated.predict_proba(X_test)[:, 1]

    return recipe


RECIPES.update(
    {
        "smote": ("5.2", smote_proba),
        "cost_sensitive_matrix": ("5.2", cost_matrix_proba),
        **{f"focal_gamma_{g:.1f}": ("5.3", focal_recipe(g)) for g in (0.0, 1.0, 2.0, 3.0)},
        "platt_calibrated": ("5.5", calibrated_recipe("sigmoid")),
        "isotonic_calibrated": ("5.5", calibrated_recipe("isotonic")),
    }
)
