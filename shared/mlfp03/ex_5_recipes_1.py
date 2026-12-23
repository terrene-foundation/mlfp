# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
Recipe for the strategy that MLFP03 Exercise 5.1 saves: the plain baseline.

Importing this module adds it to ``RECIPES``, so ``load_strategy_proba`` can
train it when the saved probabilities are missing. The settings and seed are
those of 5.1; tests/test_saved_results.py checks that both give the same
numbers. Import it only from files after 5.1: a notebook carries the recipes
it imports, and 5.1 asks the student to write this one.
"""
from __future__ import annotations

import numpy as np

from shared.mlfp03.ex_5 import RECIPES


def baseline_proba(
    X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray
) -> np.ndarray:
    """5.1: LightGBM with no adjustment for class imbalance."""
    import lightgbm as lgb

    model = lgb.LGBMClassifier(n_estimators=300, random_state=42, verbose=-1)
    model.fit(X_train, y_train)
    return model.predict_proba(X_test)[:, 1]


RECIPES["baseline"] = ("5.1", baseline_proba)
