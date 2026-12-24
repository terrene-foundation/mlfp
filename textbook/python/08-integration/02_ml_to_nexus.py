# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
# ════════════════════════════════════════════════════════════════════════
# Kailash SDK Textbook — Integration / ML to Nexus Deployment
# ════════════════════════════════════════════════════════════════════════
# OBJECTIVE: Train a model → check its ONNX copy → serve via InferenceServer
#            → expose it through Nexus
# LEVEL: Advanced
# PARITY: Python-only (full stack integration)
# VALIDATES: TrainingPipeline → ModelRegistry → OnnxBridge.validate()
#            → InferenceServer.predict() → Nexus handler
#
# Run: uv run python textbook/python/08-integration/02_ml_to_nexus.py
# ════════════════════════════════════════════════════════════════════════
"""

from __future__ import annotations

import asyncio
import pickle
import tempfile
from pathlib import Path

import httpx
import numpy as np
import polars as pl

from kailash.db.connection import ConnectionManager
from kailash_ml import (
    FeatureField,
    FeatureSchema,
    InferenceServer,
    ModelRegistry,
    OnnxBridge,
    TrainingPipeline,
)
from kailash_ml.engines.model_registry import LocalFileArtifactStore
from kailash_ml.engines.training_pipeline import EvalSpec, ModelSpec
from nexus import Nexus

# ── 1. The deployment pipeline ──────────────────────────────────────
# Full path from training to a web request:
#
#   TrainingPipeline.train()          train, score and register the model
#   OnnxBridge.validate()             check the ONNX copy gives the same answers
#   ModelRegistry.promote_model()     mark the version as production
#   InferenceServer.from_registry()   find the production version
#   InferenceServer.start()           load it
#   @app.handler("predict")           let Nexus receive the requests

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

schema = FeatureSchema(
    name="credit_features",
    features=[
        FeatureField(name="income", dtype="float64"),
        FeatureField(name="debt_ratio", dtype="float64"),
    ],
    entity_id_column="applicant_id",
)


async def main(work_dir: Path) -> None:
    conn = ConnectionManager(f"sqlite:///{work_dir / 'registry.db'}")
    app = Nexus(enable_durability=False)
    await conn.initialize()

    try:
        # ── 2. Train and register ───────────────────────────────────

        registry = ModelRegistry(conn, LocalFileArtifactStore(work_dir / "artifacts"))
        trained = await TrainingPipeline(feature_store=None, registry=registry).train(
            data=df,
            schema=schema,
            model_spec=ModelSpec(
                model_class="sklearn.linear_model.LogisticRegression",
                hyperparameters={"max_iter": 500},
            ),
            eval_spec=EvalSpec(metrics=["accuracy"], min_threshold={"accuracy": 0.75}),
            experiment_name="credit_scorer",
        )
        version = trained.model_version
        if version is None:
            raise RuntimeError(
                "The model missed the threshold, so it was not registered"
            )

        # ── 3. Check the ONNX copy ──────────────────────────────────
        # The registry saved two files: model.pkl (the Python object) and
        # model.onnx (the copy that InferenceServer loads).  A conversion
        # can finish without an error and still give wrong answers, so
        # compare the two before you promote.  Use real checks here, not
        # assert: Python can be told to skip asserts.

        if version.onnx_status != "success":
            raise RuntimeError("There is no ONNX copy to serve")
        onnx_path = work_dir / "model.onnx"
        onnx_path.write_bytes(
            await registry.load_artifact("credit_scorer", version.version, "model.onnx")
        )
        # Only unpickle files that you or your team registered
        model = pickle.loads(
            await registry.load_artifact("credit_scorer", version.version)
        )
        check = OnnxBridge().validate(
            model, onnx_path, df.select("income", "debt_ratio").to_numpy()
        )
        if not check.valid or check.n_samples != df.height:
            raise RuntimeError("The ONNX copy failed the check: do not promote it")

        await registry.promote_model(
            "credit_scorer",
            version.version,
            "production",
            reason="ONNX copy matches the trained model",
        )

        # ── 4. Start the InferenceServer ────────────────────────────
        # start() loads the model but does not open a network port.
        # Receiving requests is the job of Nexus.

        server = await InferenceServer.from_registry(
            "credit_scorer@production", registry=registry
        )
        await server.start()
        assert server.health()["status"] == "healthy"

        # ── 5. Register the Nexus handler ───────────────────────────
        # Nexus reads the inputs from the function signature.  One
        # registration makes "predict" available as a web endpoint and a
        # command.  In this version, AI agents cannot call it as a tool: see
        # 02-nexus/03_mcp_transport.py for the form that works for them.
        #
        # SECURITY: this app has no login check.  That is safe here, because
        # we never open a port.

        @app.handler("predict", description="Predict whether an applicant defaults")
        async def predict(income: float, debt_ratio: float) -> dict:
            # Keep the features in the same order as the schema
            answer = await server.predict({"income": income, "debt_ratio": debt_ratio})
            return {
                "defaulted": answer["predictions"][0],
                "model_version": server.config.model_version,
            }

        # ── 6. Send real requests ───────────────────────────────────
        # ASGITransport passes HTTP requests straight to the app, so we can
        # test the endpoint without opening a port.
        #
        # app.start() opens two ports to every machine that can reach yours.
        # So before you call it in production, do both of these things:
        #   1. Install NexusAuthPlugin, so that the HTTP port (8000) checks
        #      logins.  See 02-nexus/06_presets.py, section 8.
        #   2. Block the MCP port (3001) with a firewall.  The plugin does
        #      not protect it.
        # Clients then send requests, with their login token, to
        #   POST http://<host>:8000/workflows/predict/execute

        transport = httpx.ASGITransport(app=app.fastapi_app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://test"
        ) as client:
            for inputs, expected in (
                ({"income": 9.0, "debt_ratio": 0.05}, 0),  # Safe applicant
                ({"income": 1.5, "debt_ratio": 0.95}, 1),  # Risky applicant
            ):
                response = await client.post(
                    "/workflows/predict/execute", json={"inputs": inputs}
                )
                assert response.status_code == 200
                output = response.json()["outputs"]["handler"]
                assert output == {"defaulted": expected, "model_version": 1}
                print(f"{inputs} -> {output}")

        # ── 7. Shut down ────────────────────────────────────────────

        await server.stop()
        assert server.status == "stopped"

    finally:
        app.close()
        await conn.close()


with tempfile.TemporaryDirectory() as tmp:
    asyncio.run(main(Path(tmp)))

print("PASS: 08-integration/02_ml_to_nexus")
