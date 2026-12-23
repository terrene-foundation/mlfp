# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
Recipes for the strategies that MLFP03 Exercise 5.2 saves.

Importing this module adds them to ``RECIPES``, so ``load_strategy_proba``
can train one when the saved probabilities are missing. The settings and
seed are those of 5.2; tests/test_saved_results.py checks that both give the
same numbers. Import it only from files after 5.2: a notebook carries the
recipes it imports, and 5.2 asks the student to write these.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from shared.mlfp03.ex_5 import DEFAULT_COSTS, RECIPES
from shared.mlfp03.ex_5_recipes_1 import baseline_proba  # noqa: F401 — adds 5.1's


def lightgbm_proba(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    sample_weight: np.ndarray | None = None,
    **params: Any,
) -> np.ndarray:
    """P(default) on X_test from the LightGBM settings that 5.2 uses throughout."""
    import lightgbm as lgb

    model = lgb.LGBMClassifier(n_estimators=300, random_state=42, verbose=-1, **params)
    model.fit(X_train, y_train, sample_weight=sample_weight)
    return model.predict_proba(X_test)[:, 1]


def class_balance_weight(y_train: np.ndarray) -> float:
    """Non-defaulters per defaulter in the training rows."""
    pos_rate = float(y_train.mean())
    return (1 - pos_rate) / pos_rate


def class_weight_proba(
    X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray
) -> np.ndarray:
    """5.2: LightGBM with defaulters weighted up to balance the classes."""
    weight = class_balance_weight(y_train)
    return lightgbm_proba(X_train, y_train, X_test, scale_pos_weight=weight)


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


RECIPES["smote"] = ("5.2", smote_proba)
RECIPES["cost_sensitive_scale"] = ("5.2", class_weight_proba)
RECIPES["cost_sensitive_matrix"] = ("5.2", cost_matrix_proba)
