# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
# ════════════════════════════════════════════════════════════════════════
# Kailash SDK Textbook — Integration / ML to Registry Pipeline
# ════════════════════════════════════════════════════════════════════════
# OBJECTIVE: Train a model → register in ModelRegistry → promote to production
# LEVEL: Intermediate
# PARITY: Python-only (Rust ML is architecturally different)
# VALIDATES: TrainingPipeline.train() → ModelRegistry → promote_model()
#            → load_artifact()
#
# Run: uv run python textbook/python/08-integration/01_ml_to_registry.py
# ════════════════════════════════════════════════════════════════════════
"""

from __future__ import annotations

import asyncio
import pickle
import tempfile
from pathlib import Path

import numpy as np
import polars as pl

from kailash.db.connection import ConnectionManager
from kailash_ml import (
    FeatureField,
    FeatureSchema,
    MetricSpec,
    ModelRegistry,
    TrainingPipeline,
)
from kailash_ml.engines.model_registry import LocalFileArtifactStore
from kailash_ml.engines.training_pipeline import EvalSpec, ModelSpec

# ── 1. Create synthetic training data ───────────────────────────────
# 200 loan applicants.  A high debt ratio makes a default (1) more likely;
# a high income makes it less likely.

rng = np.random.default_rng(42)
income = rng.normal(5.0, 1.5, 200)
debt_ratio = rng.uniform(0.0, 1.0, 200)
risk = 4.0 * debt_ratio - 0.6 * income + rng.normal(0.0, 0.4, 200)

df = pl.DataFrame(
    {
        "applicant_id": [f"a{i}" for i in range(200)],
        "income": income,
        "debt_ratio": debt_ratio,
        "defaulted": (risk > np.median(risk)).astype(int),
    }
)

assert df.shape == (200, 4)

# The schema names the feature columns and the id column.  The one column
# left over, "defaulted", is the target the model learns to predict.
schema = FeatureSchema(
    name="credit_features",
    features=[
        FeatureField(name="income", dtype="float64"),
        FeatureField(name="debt_ratio", dtype="float64"),
    ],
    entity_id_column="applicant_id",
)


async def main(work_dir: Path) -> None:
    # ── 2. Open the registry ────────────────────────────────────────
    # The database holds the facts about each model version.  The artifact
    # store holds the model files.

    conn = ConnectionManager(f"sqlite:///{work_dir / 'registry.db'}")
    await conn.initialize()

    # "finally" closes the connection even if a step fails.  An open
    # connection can stop a program from exiting.
    try:
        registry = ModelRegistry(conn, LocalFileArtifactStore(work_dir / "artifacts"))

        # ── 3. Train with TrainingPipeline ──────────────────────────
        # train() splits the data, fits the model, scores it on the held-out
        # rows and, if the scores are good enough, registers the model.
        # min_threshold is that quality gate.

        pipeline = TrainingPipeline(feature_store=None, registry=registry)
        result = await pipeline.train(
            data=df,
            schema=schema,
            model_spec=ModelSpec(
                model_class="sklearn.linear_model.LogisticRegression",
                hyperparameters={"max_iter": 500},
            ),
            eval_spec=EvalSpec(
                metrics=["accuracy", "auc"],
                min_threshold={"accuracy": 0.75},
            ),
            experiment_name="credit_scorer",
        )

        assert result.threshold_met is True
        assert result.registered is True
        assert result.metrics["accuracy"] >= 0.75
        print(f"Trained: accuracy={result.metrics['accuracy']:.2f}")

        # ── 4. Look at the registered version ───────────────────────
        # A new version always starts at the "staging" stage, together with
        # the metrics that were measured.

        version = result.model_version
        assert version is not None
        assert version.name == "credit_scorer"
        assert version.version == 1
        assert version.stage == "staging"
        assert {m.name for m in version.metrics} == {"accuracy", "auc"}
        print(f"Registered: {version.name} v{version.version} ({version.stage})")

        # A model that misses the threshold is not registered
        rejected = await pipeline.train(
            data=df,
            schema=schema,
            model_spec=ModelSpec(
                model_class="sklearn.dummy.DummyClassifier",
                hyperparameters={"strategy": "most_frequent"},
            ),
            eval_spec=EvalSpec(metrics=["accuracy"], min_threshold={"accuracy": 0.75}),
            experiment_name="credit_scorer",
        )
        assert rejected.registered is False
        assert rejected.model_version is None

        # ── 5. Promote to production ────────────────────────────────
        # Registering and promoting are two separate steps.  The gap between
        # them is where a person or a check reviews the model.

        # Use a real check before you promote, not assert: Python can be told
        # to skip asserts.
        if version is None or result.metrics["accuracy"] < 0.75:
            raise RuntimeError(
                "This model did not pass the quality gate: do not promote it"
            )

        promoted = await registry.promote_model(
            name="credit_scorer",
            version=version.version,
            target_stage="production",
            reason="Accuracy is above the 0.75 threshold",
        )
        assert promoted.stage == "production"

        in_production = await registry.get_model("credit_scorer", stage="production")
        assert in_production.version == 1
        print("Model promoted to production")

        # ── 6. Load the production model and use it ─────────────────
        # Artifacts are bytes.  Unpickling runs code stored in the file, so
        # only load models that you or your team registered.

        artifact = await registry.load_artifact("credit_scorer", in_production.version)
        assert isinstance(artifact, bytes)
        model = pickle.loads(artifact)
        safe_applicant, risky_applicant = [9.0, 0.05], [1.5, 0.95]
        assert model.predict([safe_applicant, risky_applicant]).tolist() == [0, 1]

        # ── 7. Register a model you trained yourself ────────────────
        # If you train outside TrainingPipeline, call register_model().  It
        # takes artifact=bytes, NOT the model object.

        manual = await registry.register_model(
            name="credit_scorer",
            artifact=pickle.dumps(model),
            metrics=[
                MetricSpec(name="accuracy", value=result.metrics["accuracy"]),
            ],
        )
        assert manual.version == 2
        assert manual.stage == "staging"

        # ── 8. The pattern in one line ──────────────────────────────
        # TrainingPipeline.train() → ModelRegistry.promote_model()
        # → InferenceServer (next: 02_ml_to_nexus.py)

    finally:
        await conn.close()


with tempfile.TemporaryDirectory() as tmp:
    asyncio.run(main(Path(tmp)))

print("PASS: 08-integration/01_ml_to_registry")
