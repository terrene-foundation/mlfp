# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""MLFP02 Exercise 3.1: our BCa interval is the one SciPy computes."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy import stats


@pytest.fixture()
def bca_interval(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.chdir(tmp_path)  # the shared file makes an output folder
    from shared.mlfp02.ex_3 import bca_interval

    return bca_interval


@pytest.mark.parametrize("level", [0.90, 0.95])
@pytest.mark.parametrize("kind", ["conversions", "skewed"])
def test_same_interval_as_scipy(bca_interval, kind: str, level: float) -> None:
    rng = np.random.default_rng(7)
    if kind == "conversions":
        treatment = (rng.random(900) < 0.04).astype(float)
        control = (rng.random(1200) < 0.02).astype(float)
    else:
        treatment, control = rng.exponential(3.0, 80), rng.exponential(1.0, 50)
    scipy_result = stats.bootstrap(
        (treatment, control),
        lambda t, c, axis: t.mean(axis=axis) - c.mean(axis=axis),
        n_resamples=4000,
        confidence_level=level,
        method="BCa",
        random_state=1,
    )
    boot = scipy_result.bootstrap_distribution
    ours = bca_interval(boot, treatment, control, level=level)
    np.testing.assert_allclose(ours, scipy_result.confidence_interval, rtol=1e-9)
    tail = 50 * (1 - level)
    assert not np.allclose(ours, np.percentile(boot, [tail, 100 - tail]), rtol=1e-6)


@pytest.mark.parametrize(
    ("treatment", "control"),
    [
        ([1.0, 1.0, 1.0], [0.0, 0.0]),  # nobody differs within a group
        ([3.0], [1.0, 2.0, 4.0]),  # one user
        ([1.0, 2.0, 4.0], [3.0]),
    ],
)
def test_data_without_an_interval_is_explained(bca_interval, treatment, control) -> None:
    treatment, control = np.array(treatment), np.array(control)
    observed = treatment.mean() - control.mean()
    boot = observed + np.array([-0.5, 0.0, 0.5])
    with pytest.raises(ValueError, match="at least two users.*must not all be the same"):
        bca_interval(boot, treatment, control)


@pytest.mark.parametrize("side", [-1.0, 1.0])
def test_resamples_all_on_one_side_are_explained(bca_interval, side: float) -> None:
    treatment, control = np.array([5.0, 6.0, 8.0]), np.array([1.0, 2.0, 4.0])
    boot = treatment.mean() - control.mean() + side * np.array([1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="same side of the observed difference"):
        bca_interval(boot, treatment, control)


def test_groups_in_the_wrong_order_are_explained(bca_interval) -> None:
    treatment, control = np.array([5.0, 6.0, 8.0]), np.array([1.0, 2.0, 4.0])
    boot = treatment.mean() - control.mean() + np.array([-0.5, 0.0, 0.5])
    with pytest.raises(ValueError, match="treatment first, then control"):
        bca_interval(boot, control, treatment)
