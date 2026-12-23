# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
Recipes for the strategies that MLFP03 Exercise 5.5 saves: calibration.

Importing this module adds them to ``RECIPES``, so ``load_strategy_proba``
can train one when the saved probabilities are missing. The settings and
seed are those of 5.5; tests/test_saved_results.py checks that both give the
same numbers. Import it only from files after 5.5: a notebook carries the
recipes it imports, and 5.5 asks the student to write these.
"""
from __future__ import annotations

import asyncio

import numpy as np
import polars as pl
from sklearn.model_selection import train_test_split

from shared.mlfp03.ex_5 import RECIPES, Recipe
from shared.mlfp03.ex_5_recipes_2 import class_balance_weight
from shared.mlfp03.ex_5_recipes_3 import focal_recipe  # noqa: F401 — adds 5.1's to 5.3's


def calibrated_recipe(method: str) -> Recipe:
    """5.5: the class-weighted model, calibrated on 20% held-out training rows."""

    def recipe(
        X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray
    ) -> np.ndarray:
        import lightgbm as lgb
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


RECIPES["platt_calibrated"] = ("5.5", calibrated_recipe("sigmoid"))
RECIPES["isotonic_calibrated"] = ("5.5", calibrated_recipe("isotonic"))
