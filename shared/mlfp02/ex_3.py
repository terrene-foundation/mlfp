# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
Shared infrastructure for MLFP02 Exercise 3 — A/B testing & multiple comparisons.

Contains: experiment data loading, group extraction, SRM check, common constants,
and small statistical helpers reused across the four technique files:

    01_bootstrap_power.py    — bootstrap CIs + MDE + power curves
    02_hypothesis_testing.py — two-proportion z-test + effect sizes
    03_multiple_testing.py   — Bonferroni + BH-FDR + FDR simulation
    04_permutation_test.py   — distribution-free alternative
    05_parametric_bootstrap.py — resample from a fitted model vs the data
    06_one_sample_one_tailed.py — one-sample t + directional tests

Technique-specific code (the actual corrections, permutation loops, power
formulas) does NOT belong here — each technique file owns its own logic.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import numpy as np
import polars as pl
from scipy import stats

from shared.data_loader import MLFPDataLoader

# ════════════════════════════════════════════════════════════════════════
# CONSTANTS
# ════════════════════════════════════════════════════════════════════════

ALPHA: float = 0.05
POWER_TARGET: float = 0.80
N_BOOTSTRAP: int = 10_000
N_PERMUTATIONS: int = 10_000
RANDOM_SEED: int = 42

OUTPUT_DIR = Path("outputs") / "mlfp02_ex3_ab_testing"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# The experiment was DESIGNED with unequal allocation across four arms.
# SRM must be tested against this design, never against a default 50/50.
DESIGNED_ALLOCATION: dict[str, float] = {
    "control": 0.40,
    "treatment_a": 0.35,
    "treatment_b": 0.15,
    "variant_c": 0.10,
}

# Exercise 3 compares ONE treatment arm with control. Pooling several
# different treatments into one "treatment" group would estimate a
# meaningless mixture of effects.
TREATMENT_ARM: str = "treatment_a"

# Binary success event: a "qualifying order" — a basket of at least $50
# (metric_value is basket value in SGD). Nearly every user has
# metric_value > 0, so "> 0" would give a ~99% "conversion" rate.
CONVERSION_THRESHOLD: float = 50.0


# ════════════════════════════════════════════════════════════════════════
# DATA LOADING — Singapore e-commerce A/B test
# ════════════════════════════════════════════════════════════════════════


def load_experiment_all() -> pl.DataFrame:
    """Load every arm of the experiment (control + three variants).

    Columns: user_id, experiment_group, metric_value, pre_metric_value,
             revenue, timestamp, segment, platform, country, converted.

    `converted` = 1 when the user placed a qualifying order
    (metric_value >= CONVERSION_THRESHOLD).
    """
    loader = MLFPDataLoader()
    df = loader.load("mlfp02", "experiment_data.parquet")
    return df.with_columns(
        (pl.col("metric_value") >= CONVERSION_THRESHOLD)
        .cast(pl.Int8)
        .alias("converted")
    )


def designed_control_share(arm: str = TREATMENT_ARM) -> float:
    """Designed share of control within the (control, arm) pair."""
    c = DESIGNED_ALLOCATION["control"]
    return c / (c + DESIGNED_ALLOCATION[arm])


def load_experiment(arm: str = TREATMENT_ARM) -> pl.DataFrame:
    """Control vs ONE treatment arm, with a `group` column in {control, treatment}.

    Only these two arms are kept, so every downstream comparison is a
    clean two-arm contrast. Run `srm_check_multi` on `load_experiment_all()`
    first to confirm the arms you analyse were allocated as designed.
    """
    df = load_experiment_all().filter(
        pl.col("experiment_group").is_in(["control", arm])
    )
    return df.with_columns(
        pl.when(pl.col("experiment_group") == "control")
        .then(pl.lit("control"))
        .otherwise(pl.lit("treatment"))
        .alias("group")
    )


def split_groups(df: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Return (control_df, treatment_df)."""
    control = df.filter(pl.col("group") == "control")
    treatment = df.filter(pl.col("group") == "treatment")
    return control, treatment


def conversion_arrays(df: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return (control_converted, treatment_converted) as float64 arrays."""
    control, treatment = split_groups(df)
    c = control["converted"].to_numpy().astype(np.float64)
    t = treatment["converted"].to_numpy().astype(np.float64)
    return c, t


def revenue_arrays(df: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return (control_revenue, treatment_revenue) as float64 arrays."""
    control, treatment = split_groups(df)
    c = control["revenue"].to_numpy().astype(np.float64)
    t = treatment["revenue"].to_numpy().astype(np.float64)
    return c, t


# ════════════════════════════════════════════════════════════════════════
# SANITY CHECKS — SRM
# ════════════════════════════════════════════════════════════════════════


def srm_check(
    n_control: int, n_treatment: int, expected_ratio: float
) -> dict[str, Any]:
    """χ² goodness-of-fit test for Sample Ratio Mismatch on a two-arm pair.

    `expected_ratio` is the DESIGNED share of control within the pair
    (see `designed_control_share`). There is deliberately no 50/50
    default: testing an unequal design against 50/50 always "detects" SRM.

    Returns dict with chi2, p_value, a boolean `srm`, and a verdict.
    SRM indicates randomisation bugs, bot traffic, or pipeline issues —
    if p < 0.01 do NOT trust downstream test results.
    """
    n_total = n_control + n_treatment
    expected = np.array([n_total * expected_ratio, n_total * (1 - expected_ratio)])
    observed = np.array([n_control, n_treatment])
    chi2, p = stats.chisquare(observed, f_exp=expected)
    verdict = (
        "SRM DETECTED — investigate randomisation"
        if p < 0.01
        else "OK — sample split consistent"
    )
    return {"chi2": float(chi2), "p_value": float(p), "srm": bool(p < 0.01), "verdict": verdict}


def srm_check_multi(
    counts: dict[str, int], allocation: dict[str, float] = DESIGNED_ALLOCATION
) -> dict[str, Any]:
    """χ² SRM test across ALL arms against the designed allocation.

    Returns chi2, p_value, srm flag, and a per-arm table (observed share,
    designed share, standardised residual) so you can see WHICH arm is
    mis-allocated, not just that something is wrong.
    """
    arms = list(allocation)
    observed = np.array([counts[a] for a in arms], dtype=np.float64)
    n_total = observed.sum()
    expected = np.array([allocation[a] for a in arms]) * n_total
    chi2, p = stats.chisquare(observed, f_exp=expected)
    per_arm = {
        a: {
            "observed": int(observed[i]),
            "observed_share": float(observed[i] / n_total),
            "designed_share": float(allocation[a]),
            "std_residual": float((observed[i] - expected[i]) / np.sqrt(expected[i])),
        }
        for i, a in enumerate(arms)
    }
    return {
        "chi2": float(chi2),
        "p_value": float(p),
        "srm": bool(p < 0.01),
        "per_arm": per_arm,
    }


# ════════════════════════════════════════════════════════════════════════
# SMALL REUSABLE STATS
# ════════════════════════════════════════════════════════════════════════


def two_proportion_ztest(
    p_control: float, p_treatment: float, n_control: int, n_treatment: int
) -> tuple[float, float]:
    """Pooled two-proportion z-test. Returns (z_stat, two_sided_p_value)."""
    p_pool = (p_control * n_control + p_treatment * n_treatment) / (
        n_control + n_treatment
    )
    se = np.sqrt(p_pool * (1 - p_pool) * (1 / n_control + 1 / n_treatment))
    z = (p_treatment - p_control) / se if se > 0 else 0.0
    p_value = 2 * (1 - stats.norm.cdf(abs(z)))
    return float(z), float(p_value)


def cohens_h(p1: float, p2: float) -> float:
    """Cohen's h effect size for two proportions."""
    return float(2 * (np.arcsin(np.sqrt(p2)) - np.arcsin(np.sqrt(p1))))


def cohens_d(x1: np.ndarray, x2: np.ndarray) -> float:
    """Pooled Cohen's d effect size for two samples."""
    s_pool = np.sqrt((x1.var(ddof=1) + x2.var(ddof=1)) / 2)
    return float((x2.mean() - x1.mean()) / s_pool) if s_pool > 0 else 0.0


def interpret_magnitude(abs_effect: float) -> str:
    """Cohen convention: <0.2 negligible, <0.5 small, <0.8 medium, else large."""
    if abs_effect < 0.2:
        return "negligible"
    if abs_effect < 0.5:
        return "small"
    if abs_effect < 0.8:
        return "medium"
    return "large"


def print_header(title: str) -> None:
    """Consistent banner for each technique file."""
    print("=" * 70)
    print(f"  {title}")


# ════════════════════════════════════════════════════════════════════════
# BCa INTERVAL — for a difference of two means
# ════════════════════════════════════════════════════════════════════════


def bca_interval(
    boot_diffs: np.ndarray,
    treatment: np.ndarray,
    control: np.ndarray,
    level: float = 0.95,
) -> tuple[float, float]:
    """BCa interval for ``treatment.mean() - control.mean()``.

    BCa moves the two percentiles that we read from ``boot_diffs``:

    - bias: how far the observed difference is from the bootstrap median
    - acceleration: how skewed the effect of leaving out one user is

    SciPy leaves out every user in turn and copies the data each time, which
    takes many minutes for hundreds of thousands of users. Without user i, a
    mean is ``(total - x_i) / (n - 1)``, so here one line gives all of them.

    Raises ValueError when the data gives no usable bias or acceleration.
    """
    observed = treatment.mean() - control.mean()
    below = (np.mean(boot_diffs < observed) + np.mean(boot_diffs <= observed)) / 2
    bias = stats.norm.ppf(below)

    cubes = squares = 0.0
    with np.errstate(divide="ignore", invalid="ignore"):  # checked just below
        for values, sign in ((treatment, 1.0), (control, -1.0)):
            n = len(values)
            without_one = sign * (values.sum() - values) / (n - 1)
            effect = (n - 1) * (without_one.mean() - without_one)
            cubes += np.sum(effect**3) / n**3
            squares += np.sum(effect**2) / n**2
        acceleration = cubes / (6 * squares**1.5)
    if not np.isfinite(acceleration):
        raise ValueError(
            "No BCa interval: each group needs at least two users, and the values "
            "must not all be the same."
        )
    if not np.isfinite(bias):
        raise ValueError(
            "No BCa interval: every resampled difference is on the same side of the "
            "observed difference. Check that boot_diffs holds treatment minus control "
            "and that you passed treatment first, then control."
        )

    tail = (1 - level) / 2
    z = bias + stats.norm.ppf([tail, 1 - tail])
    shares = stats.norm.cdf(bias + z / (1 - acceleration * z))
    low, high = np.percentile(boot_diffs, 100 * shares)
    return float(low), float(high)


# ════════════════════════════════════════════════════════════════════════
# PARAMETRIC BOOTSTRAP — resample from a FITTED model, not the data
# ════════════════════════════════════════════════════════════════════════


def parametric_bootstrap_statistic(
    sampler: Callable[[np.random.Generator, int], np.ndarray],
    n: int,
    statistic: Callable[[np.ndarray], float],
    n_boot: int = N_BOOTSTRAP,
    seed: int = RANDOM_SEED,
) -> np.ndarray:
    """Parametric bootstrap: draw fresh size-n samples from a fitted model.

    ``sampler(rng, n)`` must return n synthetic draws from the fitted
    distribution (e.g. a Normal parameterised by the sample moments). The
    bootstrap distribution of ``statistic`` is then computed entirely under
    the model — powerful when the model is right, misleading when it is not.
    """
    rng = np.random.default_rng(seed)
    out = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        out[i] = statistic(sampler(rng, n))
    return out


# ════════════════════════════════════════════════════════════════════════
# EXPERIMENT TRACKING — kailash-ml ExperimentTracker
# ════════════════════════════════════════════════════════════════════════

TRACKER_STORE_URL = (
    f"sqlite:///{(OUTPUT_DIR / 'experiments.db').resolve().as_posix()}"
)


def track_train_run(
    experiment: str,
    run_name: str,
    params: dict[str, str],
    metrics: dict[str, float],
) -> str:
    """Log one Train-phase run to ExperimentTracker (sync wrapper).

    Returns the run_id. The tracker is closed in a finally block — kailash-ml
    holds the store connection open until close() is called.
    """
    import asyncio

    async def _log() -> str:
        from kailash_ml import ExperimentTracker

        tracker = await ExperimentTracker.create(store_url=TRACKER_STORE_URL)
        try:
            async with tracker.track(
                experiment=experiment, run_name=run_name
            ) as run:
                await run.log_params(params)
                await run.log_metrics(metrics)
                return run.run_id
        finally:
            await tracker.close()

    return asyncio.run(_log())
    print("=" * 70)
