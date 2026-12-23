# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
Recipes for the strategies that MLFP03 Exercise 5.3 saves: focal loss.

Importing this module adds them to ``RECIPES``, so ``load_strategy_proba``
can train one when the saved probabilities are missing. The settings and
seed are those of 5.3; tests/test_saved_results.py checks that both give the
same numbers. Import it only from files after 5.3: a notebook carries the
recipes it imports, and 5.3 asks the student to write these.
"""
from __future__ import annotations

import numpy as np

from shared.mlfp03.ex_5 import RECIPES, Recipe
from shared.mlfp03.ex_5_recipes_2 import smote_proba  # noqa: F401 — adds 5.1's and 5.2's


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
        import lightgbm as lgb

        pos_rate = float(y_train.mean())
        base_margin = float(np.log(pos_rate / (1 - pos_rate)))
        model = lgb.LGBMClassifier(
            n_estimators=300, objective=objective, random_state=42, verbose=-1
        )
        model.fit(X_train, y_train, init_score=np.full(len(y_train), base_margin))
        return to_proba(model.predict(X_test, raw_score=True) + base_margin)

    return recipe


for _gamma in (0.0, 1.0, 2.0, 3.0):
    RECIPES[f"focal_gamma_{_gamma:.1f}"] = ("5.3", focal_recipe(_gamma))
