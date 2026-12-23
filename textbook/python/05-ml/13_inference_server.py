# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
# ════════════════════════════════════════════════════════════════════════
# Kailash SDK Textbook — ML / InferenceServer
# ════════════════════════════════════════════════════════════════════════
# OBJECTIVE: Serve model predictions via InferenceServer.  Covers loading
#            a registered model, single-record and batch predict(),
#            choosing a version or stage, health checks, and shutdown.
# LEVEL: Intermediate
# PARITY: Python-only (kailash-ml has no Rust counterpart)
# VALIDATES: InferenceServer, InferenceServerConfig, ServeHandle —
#            from_registry(), from_registry_many(), start(), predict(),
#            health(), stop()
#
# Run: uv run python textbook/python/05-ml/13_inference_server.py
# ════════════════════════════════════════════════════════════════════════
"""

from __future__ import annotations

import asyncio
import pickle
import tempfile

import polars as pl
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from kailash.db.connection import ConnectionManager
from kailash_ml import (
    FeatureField,
    FeatureSchema,
    InferenceServer,
    MetricSpec,
    ModelNotFoundError,
    ModelRegistry,
    ModelSignature,
)
from kailash_ml.engines.model_registry import LocalFileArtifactStore
from kailash_ml.errors import InferenceServerError, InvalidInputSchemaError
from kailash_ml.serving import InferenceServerConfig, ServeHandle

FEATURES = ["feat_a", "feat_b", "feat_c"]


async def main() -> None:
    # ── 1. Set up registry with a trained model ─────────────────────────

    conn = ConnectionManager("sqlite:///:memory:")
    await conn.initialize()

    # "finally" at the end closes the connection even if a step fails.  An
    # open connection can stop a program from exiting.
    try:
        with tempfile.TemporaryDirectory() as artifact_dir:
            registry = ModelRegistry(conn, LocalFileArtifactStore(artifact_dir))

            train_df = pl.DataFrame(
                {
                    "feat_a": [1.0, 3.0, 5.0, 7.0, 2.0, 4.0, 6.0, 8.0],
                    "feat_b": [2.0, 4.0, 6.0, 8.0, 1.0, 3.0, 5.0, 7.0],
                    "feat_c": [0.5, 1.5, 2.5, 3.5, 0.2, 1.2, 2.2, 3.2],
                    "label": [0, 0, 1, 1, 0, 0, 1, 1],
                }
            )
            X = train_df.select(FEATURES).to_numpy()
            y = train_df["label"].to_numpy()

            # The signature lists the input columns.  The server uses it to
            # check every request, and the registry needs it to save the ONNX
            # copy of the model that the server loads.
            signature = ModelSignature(
                input_schema=FeatureSchema(
                    name="inference_input",
                    features=[FeatureField(name=n, dtype="float64") for n in FEATURES],
                    entity_id_column="entity_id",
                ),
                output_columns=["prediction"],
                output_dtypes=["float64"],
                model_type="classifier",
            )

            # We use logistic regression, not a random forest, for a reason.
            # The server loads the ONNX copy of the model.  With onnxruntime
            # 1.26.0 or 1.27.0 (this course installs 1.27.0) and skl2onnx
            # 1.20.0, the ONNX copy of a two-class random forest gives wrong
            # labels.  onnxruntime 1.24.4 and 1.25.1 do not have this fault;
            # there, only rows where the trees vote exactly 50/50 can differ.
            #
            # You get no error: the registry still reports onnx_status
            # "success", and the server still answers.  So before you serve any
            # model, check its ONNX copy with OnnxBridge.validate(), as shown in
            # 14_onnx_bridge.py.  If the check fails, use runtime="pickle"
            # (step 9).
            model = LogisticRegression(max_iter=500).fit(X, y)
            mv1 = await registry.register_model(
                "serving_model",
                pickle.dumps(model),
                metrics=[MetricSpec(name="accuracy", value=float(model.score(X, y)))],
                signature=signature,
            )
            assert mv1.version == 1
            assert mv1.onnx_status == "success"

            # ── 2. from_registry() + start() — load the model ───────────────
            # One server serves one model version.  from_registry() finds the
            # version; start() loads the model file.  Both are async.

            server = await InferenceServer.from_registry(
                "serving_model", registry=registry
            )
            assert isinstance(server, InferenceServer)
            assert isinstance(server.config, InferenceServerConfig)
            assert server.config.model_version == 1
            assert server.config.runtime == "onnx"  # The default
            assert server.status == "starting"

            handle = await server.start()
            assert isinstance(handle, ServeHandle)
            assert server.status == "ready"
            assert handle.model_name == "serving_model"

            # The handle carries the path a web client would use.  start() does
            # NOT open a network port: predictions run inside this program.  To
            # answer real web requests, put the server behind Nexus, as shown in
            # 08-integration/02_ml_to_nexus.py.
            assert handle.urls["rest"].endswith("/predict/serving_model")

            # ── 3. predict() — single-record prediction ─────────────────────
            # Send a dict of feature values.  You get back a plain dict with a
            # list of predictions, even for one record.
            #
            # PITFALL: keep the features in the same order as the signature.
            # The server checks that every name is present, but it passes the
            # values to the model in the order you wrote them.  A different
            # order gives a wrong answer and no error.

            result = await server.predict({"feat_a": 7.0, "feat_b": 8.0, "feat_c": 3.5})
            assert result == {"predictions": [1], "framework": "onnx"}

            # A small helper makes the order safe for any input dict
            def in_signature_order(record: dict[str, float]) -> dict[str, float]:
                return {name: record[name] for name in FEATURES}

            shuffled = {"feat_c": 3.5, "feat_a": 7.0, "feat_b": 8.0}
            assert await server.predict(in_signature_order(shuffled)) == result

            # ── 4. predict() — a batch of records ────────────────────────────
            # Wrap the records in {"records": [...]}.  Answers come back in the
            # same order.

            records = train_df.select(FEATURES).to_dicts()
            batch = await server.predict({"records": records})

            assert len(batch["predictions"]) == 8
            # The served model gives the same answers as the original model
            assert batch["predictions"] == model.predict(X).tolist()

            # ── 5. health() — is the server ready? ───────────────────────────

            health = server.health()
            assert health["status"] == "healthy"
            assert health["model"] == "serving_model"
            assert health["model_version"] == 1

            # ── 6. Bad input is rejected before the model runs ───────────────

            try:
                await server.predict({"feat_a": 7.0})
                assert False, "Should reject a record with missing features"
            except InvalidInputSchemaError as exc:
                assert exc.context["missing_features"] == ["feat_b", "feat_c"]

            # ── 7. Metrics and signature come from the registry ──────────────
            # The server only predicts.  Ask the registry about the model.

            info = await registry.get_model(handle.model_name, handle.model_version)
            assert info.metrics[0].name == "accuracy"
            assert [f.name for f in info.signature.input_schema.features] == FEATURES

            # ── 8. Choose which version to serve ─────────────────────────────

            model_v2 = GradientBoostingClassifier(n_estimators=20, random_state=42)
            model_v2.fit(X, y)
            mv2 = await registry.register_model(
                "serving_model",
                pickle.dumps(model_v2),
                metrics=[
                    MetricSpec(name="accuracy", value=float(model_v2.score(X, y)))
                ],
                signature=signature,
            )
            assert mv2.version == 2

            # A running server never changes version.  Start a new one to move.
            assert server.health()["model_version"] == 1

            # "name" alone means the latest version
            latest = await InferenceServer.from_registry(
                "serving_model", registry=registry
            )
            assert latest.config.model_version == 2

            # "name:1" means version 1
            pinned = await InferenceServer.from_registry(
                "serving_model:1", registry=registry
            )
            assert pinned.config.model_version == 1

            # "name@production" means the version now at the production stage.
            # This is the usual choice, because promoting a version in the
            # registry decides what the next server will load.
            await registry.promote_model("serving_model", 1, "production")
            production = await InferenceServer.from_registry(
                "serving_model@production", registry=registry
            )
            assert production.config.model_version == 1

            # ── 9. runtime="pickle" — serve the original Python object ───────
            # ONNX files hold only the model's calculations.  A pickle file can
            # run any code when it is loaded, so you must ask for it by name,
            # and the server logs a warning.  Only use it for models you trust.

            native = await InferenceServer.from_registry(
                "serving_model:2", registry=registry, runtime="pickle"
            )
            await native.start()
            native_batch = await native.predict({"records": records})
            assert native_batch["framework"] == "native"
            assert native_batch["predictions"] == model_v2.predict(X).tolist()
            await native.stop()

            # ── 10. from_registry_many() — several models ────────────────────
            # You get a dict with one server per model name.  Start each server
            # before the first request, so users do not wait for loading.

            await registry.register_model(
                "second_model", pickle.dumps(model), signature=signature
            )
            servers = await InferenceServer.from_registry_many(
                ["serving_model", "second_model"], registry=registry
            )
            for one_server in servers.values():
                await one_server.start()
            for one_server in servers.values():
                answer = await one_server.predict(records[0])
                assert answer["predictions"] == [0]
            for one_server in servers.values():
                await one_server.stop()

            # ── 11. stop() — finish requests and unload the model ────────────

            await handle.stop()  # Same as server.stop()
            assert server.status == "stopped"

            try:
                await server.predict(records[0])
                assert False, "A stopped server should not predict"
            except InferenceServerError:
                pass  # Expected

            # ── 12. Edge case: unknown model ─────────────────────────────────

            try:
                await InferenceServer.from_registry("no_such_model", registry=registry)
                assert False, "Should raise ModelNotFoundError"
            except ModelNotFoundError:
                pass  # Expected

    finally:
        # ── 13. Clean up ─────────────────────────────────────────────────────
        await conn.close()

    print("PASS: 05-ml/13_inference_server")


asyncio.run(main())
