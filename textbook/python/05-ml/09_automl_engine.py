# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
# ════════════════════════════════════════════════════════════════════════
# Kailash SDK Textbook — ML / AutoMLEngine
# ════════════════════════════════════════════════════════════════════════
# OBJECTIVE: Automate model selection and hyperparameter optimization.
#            You describe a search space and write one trial function.
#            AutoMLEngine proposes the trials, enforces the trial, time
#            and cost limits, and keeps a record of every trial.
# LEVEL: Intermediate
# PARITY: Python-only (kailash-ml has no Rust counterpart)
# VALIDATES: AutoMLEngine, AutoMLConfig, AutoMLResult, TrialRecord,
#            ParamSpec, Trial, TrialOutcome, CostTracker, BudgetExceeded
#            — run(), CostTracker.record()
#
# Run: uv run python textbook/python/05-ml/09_automl_engine.py
# ════════════════════════════════════════════════════════════════════════
"""

from __future__ import annotations

import asyncio
import tempfile
import time

import polars as pl

from kailash.db.connection import ConnectionManager
from kailash_ml import (
    AutoMLEngine,
    FeatureField,
    FeatureSchema,
    ModelRegistry,
    TrainingPipeline,
)
from kailash_ml.automl import (
    AutoMLConfig,
    AutoMLResult,
    BudgetExceeded,
    CostTracker,
    ParamSpec,
    Trial,
    TrialOutcome,
    TrialRecord,
    microdollars_to_usd,
    usd_to_microdollars,
)
from kailash_ml.engines.model_registry import LocalFileArtifactStore
from kailash_ml.engines.training_pipeline import EvalSpec, ModelSpec


async def main() -> None:
    # ── 1. Set up infrastructure ────────────────────────────────────────
    # AutoMLEngine does not train models.  Our trial function will do that
    # with a TrainingPipeline, which saves each model in the registry.

    conn = ConnectionManager("sqlite:///:memory:")
    await conn.initialize()

    # "finally" at the end closes the connection even if a step fails.  An
    # open connection can stop a program from exiting.
    try:
        with tempfile.TemporaryDirectory() as artifact_dir:
            registry = ModelRegistry(conn, LocalFileArtifactStore(artifact_dir))
            pipeline = TrainingPipeline(feature_store=None, registry=registry)

            # The first call to the registry creates the kailash-ml tables in
            # the database.  One of them is the table where AutoMLEngine writes
            # its trial records, so we make that call before the first run.
            assert await registry.list_models() == []

            # ── 2. Create synthetic classification data ─────────────────────

            n_samples = 200
            df = pl.DataFrame(
                {
                    "entity_id": [f"e{i}" for i in range(n_samples)],
                    "feat_a": [float(i % 10) for i in range(n_samples)],
                    "feat_b": [float(i * 0.5) for i in range(n_samples)],
                    "feat_c": [float((i * 3) % 11) for i in range(n_samples)],
                    "target": [i % 2 for i in range(n_samples)],
                }
            )

            schema = FeatureSchema(
                name="automl_demo",
                features=[
                    FeatureField(name="feat_a", dtype="float64"),
                    FeatureField(name="feat_b", dtype="float64"),
                    FeatureField(name="feat_c", dtype="float64"),
                ],
                entity_id_column="entity_id",
            )

            # ── 3. AutoMLConfig — what to optimize, and the limits ───────────

            config = AutoMLConfig(
                task_type="classification",
                metric_name="accuracy",
                direction="maximize",
                search_strategy="grid",  # or "random" (the default)
                max_trials=4,  # Small for tutorial speed
                time_budget_seconds=60,
            )

            # Use "grid" or "random" here.  The engine also accepts two other names,
            # but they do not work as expected in this version:
            #   "halving"  stops with a TypeError when the run starts
            #   "bayesian" picks random values unless scikit-optimize is
            #              installed, and always searches for a HIGH score, even
            #              with direction="minimize"
            # For a Bayesian search, use HyperparameterSearch (chapter 8).

            assert config.agent is False  # Default: no LLM involved
            assert config.auto_approve is False  # Default: a person approves cost

            # ── 4. ParamSpec — the search space ──────────────────────────────
            # Each ParamSpec is one choice the engine can make.  Making the
            # model family one of the choices turns a hyperparameter search
            # into a model selection search.
            #
            # Kinds: "int", "float", "log_float" (these need low and high),
            # "categorical" (needs choices) and "bool".

            space = [
                ParamSpec(
                    name="model_class",
                    kind="categorical",
                    choices=(
                        "sklearn.ensemble.RandomForestClassifier",
                        "sklearn.ensemble.GradientBoostingClassifier",
                    ),
                ),
                ParamSpec(name="max_depth", kind="int", low=2, high=3),
            ]

            # ── 5. The trial function — train and score one candidate ────────
            # The engine passes in a Trial (a number and a set of params).  We
            # return a TrialOutcome that carries the score.

            async def classification_trial(trial: Trial) -> TrialOutcome:
                started = time.perf_counter()
                trained = await pipeline.train(
                    data=df,
                    schema=schema,
                    model_spec=ModelSpec(
                        model_class=trial.params["model_class"],
                        hyperparameters={
                            "max_depth": trial.params["max_depth"],
                            "n_estimators": 20,
                            "random_state": 42,
                        },
                    ),
                    eval_spec=EvalSpec(metrics=["accuracy", "f1"]),
                    experiment_name="automl_classification",
                )
                return TrialOutcome(
                    trial_number=trial.trial_number,
                    params=trial.params,
                    metric=trained.metrics["accuracy"],
                    metric_name="accuracy",
                    direction="maximize",
                    duration_seconds=time.perf_counter() - started,
                )

            # ── 6. Run the search ────────────────────────────────────────────
            # tenant_id and actor_id say which team owns the run and who
            # started it.  Both are required and are written to every record.
            #
            # The engine logs a "pact_missing" warning for each trial.  It means
            # no governance rules were supplied, so the only limits are the
            # ones in AutoMLConfig.  That is fine for this tutorial.

            engine = AutoMLEngine(
                config=config,
                tenant_id="textbook",
                actor_id="student",
                connection=conn,  # Save the trial records in the database
            )
            result = await engine.run(space=space, trial_fn=classification_trial)

            assert isinstance(result, AutoMLResult)
            assert result.strategy == "grid"
            assert result.completed_trials == 4  # 2 model families x 2 depths
            assert result.failed_trials == 0
            assert result.early_stopped is False
            assert result.elapsed_seconds > 0

            # ── 7. Read the result ───────────────────────────────────────────
            # best_trial is the winner.  It is None if no trial finished, so
            # check it before you use it.

            assert isinstance(result.best_trial, TrialRecord)
            assert result.best_trial.status == "completed"

            ranked = sorted(
                result.all_trials, key=lambda t: t.metric_value, reverse=True
            )
            assert result.best_trial.metric_value == ranked[0].metric_value
            for record in ranked:
                family = record.params["model_class"].rsplit(".", 1)[-1]
                print(
                    f"  trial {record.trial_number}: {family} "
                    f"depth={record.params['max_depth']} "
                    f"accuracy={record.metric_value:.3f}"
                )

            # The same records are in the database, for a later audit.
            saved = await conn.fetch(
                "SELECT trial_number, status FROM _kml_automl_trials WHERE run_id = ?",
                result.run_id,
            )
            assert len(saved) == 4

            # ── 8. Regression — a metric to minimize ─────────────────────────

            regression_df = pl.DataFrame(
                {
                    "entity_id": [f"r{i}" for i in range(n_samples)],
                    "sqft": [float(500 + i * 10) for i in range(n_samples)],
                    "bedrooms": [float(1 + i % 5) for i in range(n_samples)],
                    "price": [float(100000 + i * 5000) for i in range(n_samples)],
                }
            )
            reg_schema = FeatureSchema(
                name="automl_regression",
                features=[
                    FeatureField(name="sqft", dtype="float64"),
                    FeatureField(name="bedrooms", dtype="float64"),
                ],
                entity_id_column="entity_id",
            )

            async def regression_trial(trial: Trial) -> TrialOutcome:
                trained = await pipeline.train(
                    data=regression_df,
                    schema=reg_schema,
                    model_spec=ModelSpec(
                        model_class="sklearn.linear_model.Ridge",
                        hyperparameters={"alpha": trial.params["alpha"]},
                    ),
                    eval_spec=EvalSpec(metrics=["rmse"]),
                    experiment_name="automl_regression",
                )
                return TrialOutcome(
                    trial_number=trial.trial_number,
                    params=trial.params,
                    metric=trained.metrics["rmse"],
                    metric_name="rmse",
                    direction="minimize",
                )

            reg_engine = AutoMLEngine(
                config=AutoMLConfig(
                    task_type="regression",
                    metric_name="rmse",
                    direction="minimize",  # Lower error is better
                    search_strategy="random",
                    max_trials=3,
                ),
                tenant_id="textbook",
                actor_id="student",
                connection=conn,
            )
            reg_result = await reg_engine.run(
                space=[ParamSpec(name="alpha", kind="log_float", low=0.01, high=100.0)],
                trial_fn=regression_trial,
            )

            assert reg_result.completed_trials == 3
            assert reg_result.best_trial is not None
            assert reg_result.best_trial.metric_value == min(
                t.metric_value for t in reg_result.all_trials
            )

            # ── 9. One failed trial does not stop the run ────────────────────
            # If the trial function raises, the engine records the error and
            # moves on.  Always look at failed_trials before you trust a result.

            async def sometimes_fails(trial: Trial) -> TrialOutcome:
                if trial.params["max_depth"] == 0:
                    raise ValueError("max_depth must be at least 1")
                return TrialOutcome(
                    trial_number=trial.trial_number,
                    params=trial.params,
                    metric=0.5,
                    metric_name="accuracy",
                    direction="maximize",
                )

            fail_result = await AutoMLEngine(
                config=config, tenant_id="textbook", actor_id="student", connection=conn
            ).run(
                space=[ParamSpec(name="max_depth", kind="int", low=0, high=2)],
                trial_fn=sometimes_fails,
            )

            assert fail_result.failed_trials == 1
            assert fail_result.completed_trials == 2
            failed = [t for t in fail_result.all_trials if t.status == "failed"]
            assert "max_depth must be at least 1" in failed[0].error

            # ── 10. Cost limits — approval first, then budget ────────────────
            # Some trials cost money: cloud training, or a paid API call.  Tell
            # the engine what a trial will cost and it checks two things.
            #
            # Money is counted in microdollars, which are whole numbers.
            # 1 USD = 1,000,000 microdollars.

            assert usd_to_microdollars(0.10) == 100_000
            assert microdollars_to_usd(100_000) == 0.10

            cheap_space = [ParamSpec(name="max_depth", kind="int", low=1, high=4)]

            async def quick_trial(trial: Trial) -> TrialOutcome:
                return TrialOutcome(
                    trial_number=trial.trial_number,
                    params=trial.params,
                    metric=float(trial.params["max_depth"]),
                    metric_name="accuracy",
                    direction="maximize",
                )

            def four_cents(trial: Trial) -> int:
                return usd_to_microdollars(0.04)

            # Check 1: approval.  A trial that costs more than the auto-approve
            # threshold (default 0) stops the run until a person agrees.
            needs_approval = await AutoMLEngine(
                config=config, tenant_id="textbook", actor_id="student", connection=conn
            ).run(
                space=cheap_space,
                trial_fn=quick_trial,
                estimate_trial_cost_microdollars=four_cents,
            )
            assert needs_approval.early_stopped is True
            assert needs_approval.early_stopped_reason == "promotion_requires_approval"
            assert needs_approval.completed_trials == 0
            assert needs_approval.best_trial is None

            # Check 2: budget.  Here trials up to 5 cents are approved, but the
            # whole run may spend only 10 cents.  Two trials fit; a third does
            # not.
            capped = await AutoMLEngine(
                config=AutoMLConfig(
                    search_strategy="grid",
                    max_trials=4,
                    auto_approve_threshold_microdollars=usd_to_microdollars(0.05),
                    total_budget_microdollars=usd_to_microdollars(0.10),
                ),
                tenant_id="textbook",
                actor_id="student",
                connection=conn,
            ).run(
                space=cheap_space,
                trial_fn=quick_trial,
                estimate_trial_cost_microdollars=four_cents,
            )
            assert capped.early_stopped_reason == "cost_budget_exhausted"
            assert capped.completed_trials == 2
            assert capped.cumulative_cost_microdollars == 80_000

            # ── 11. CostTracker — the budget guard on its own ────────────────
            # AutoMLEngine uses a CostTracker inside.  You can use one directly
            # to cap any other spending.

            tracker = CostTracker.from_usd(ceiling_usd=0.10, tenant_id="textbook")
            await tracker.record(microdollars=60_000, kind="trial")
            assert tracker.cumulative_microdollars == 60_000
            assert tracker.remaining_microdollars == 40_000

            try:
                await tracker.record(microdollars=50_000, kind="trial")
                assert False, "Should raise BudgetExceeded"
            except BudgetExceeded as exc:
                assert exc.remaining_microdollars == 40_000
            assert tracker.cumulative_microdollars == 60_000  # Nothing was added

            # A budget must be a finite number that is not negative
            for bad_budget in (-1.0, float("inf"), float("nan")):
                try:
                    CostTracker.from_usd(ceiling_usd=bad_budget, tenant_id="textbook")
                    assert False, f"Should reject a budget of {bad_budget}"
                except ValueError:
                    pass  # Expected

            # ── 12. AutoMLConfig — bad settings are rejected early ───────────

            for bad_setting in (
                {"max_llm_cost_usd": float("nan")},
                {"max_llm_cost_usd": float("inf")},
                {"max_llm_cost_usd": -5.0},
                {"time_budget_seconds": 0},
                {"max_trials": 0},
                {"task_type": "unsupervised"},
                {"direction": "up"},
            ):
                try:
                    AutoMLConfig(**bad_setting)
                    assert False, f"Should reject {bad_setting}"
                except ValueError:
                    pass  # Expected

            # ── 13. Using an LLM — opt in on purpose ─────────────────────────
            # agent=True does not call an LLM.  An LLM is used only if YOUR
            # trial function or search strategy calls one.  What the flag does
            # is give the run a spending limit: when total_budget_microdollars
            # is 0, max_llm_cost_usd becomes the budget.  Without the flag, a
            # total budget of 0 means "no limit".

            agent_engine = AutoMLEngine(
                config=AutoMLConfig(agent=True, max_llm_cost_usd=5.0),
                tenant_id="textbook",
                actor_id="student",
            )
            assert agent_engine.cost_tracker.ceiling_microdollars == 5_000_000
            assert engine.cost_tracker.ceiling_microdollars == 0  # No limit

            # ── 14. Export the results ───────────────────────────────────────

            exported = result.to_dict()
            assert exported["run_id"] == result.run_id
            assert exported["best_trial"]["params"] == result.best_trial.params
            assert len(exported["all_trials"]) == 4
            assert config.to_dict()["metric_name"] == "accuracy"

            # ── 15. Edge cases: empty space, unknown strategy ────────────────

            try:
                await engine.run(space=[], trial_fn=quick_trial)
                assert False, "Should reject an empty search space"
            except ValueError:
                pass  # Expected

            bad_strategy = AutoMLEngine(
                config=AutoMLConfig(search_strategy="guess"),
                tenant_id="textbook",
                actor_id="student",
            )
            try:
                await bad_strategy.run(space=cheap_space, trial_fn=quick_trial)
                assert False, "Should reject an unknown strategy"
            except ValueError:
                pass  # Expected

    finally:
        # ── 16. Clean up ─────────────────────────────────────────────────────
        await conn.close()

    print("PASS: 05-ml/09_automl_engine")


asyncio.run(main())
