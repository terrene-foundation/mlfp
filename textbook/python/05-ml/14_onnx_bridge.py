# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
# ════════════════════════════════════════════════════════════════════════
# Kailash SDK Textbook — ML / OnnxBridge
# ════════════════════════════════════════════════════════════════════════
# OBJECTIVE: Export trained models to ONNX format for cross-runtime
#            serving ("train in Python, serve in Rust").  Covers
#            pre-flight compatibility checks, export, and post-export
#            numerical validation.
# LEVEL: Intermediate
# PARITY: Python-only (kailash-ml has no Rust counterpart)
# VALIDATES: OnnxBridge, OnnxCompatibility, OnnxExportResult,
#            OnnxValidationResult — check_compatibility(), export(),
#            validate()
#
# Run: uv run python textbook/python/05-ml/14_onnx_bridge.py
# ════════════════════════════════════════════════════════════════════════
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression, Ridge

from kailash_ml import FeatureField, FeatureSchema, ModelSignature, OnnxBridge
from kailash_ml.bridge.onnx_bridge import (
    OnnxCompatibility,
    OnnxExportResult,
    OnnxValidationResult,
)

# ── 1. Instantiate OnnxBridge ───────────────────────────────────────

bridge = OnnxBridge()
assert isinstance(bridge, OnnxBridge)

# ── 2. Train models for export ──────────────────────────────────────

X_train = np.array(
    [
        [1.0, 2.0, 0.5],
        [3.0, 4.0, 1.5],
        [5.0, 6.0, 2.5],
        [7.0, 8.0, 3.5],
        [2.0, 1.0, 0.2],
        [4.0, 3.0, 1.2],
        [6.0, 5.0, 2.2],
        [8.0, 7.0, 3.2],
    ]
)
y_cls = np.array([0, 1, 0, 1, 0, 1, 0, 1])
y_reg = np.array([10.0, 20.0, 30.0, 40.0, 15.0, 25.0, 35.0, 45.0])

rf = RandomForestClassifier(n_estimators=10, random_state=42)
rf.fit(X_train, y_cls)

gb = GradientBoostingClassifier(n_estimators=10, random_state=42)
gb.fit(X_train, y_cls)

lr = LogisticRegression(max_iter=200, random_state=42)
lr.fit(X_train, y_cls)

ridge = Ridge(alpha=1.0)
ridge.fit(X_train, y_reg)

# ── 3. check_compatibility() — pre-flight check ─────────────────────
# This is a quick lookup by framework and model name.  "guaranteed" means a
# converter exists for this kind of model.  It does not test your model, so
# you still need validate() in step 5.

rf_compat = bridge.check_compatibility(rf, "sklearn")
assert isinstance(rf_compat, OnnxCompatibility)
assert rf_compat.compatible is True
assert rf_compat.confidence == "guaranteed"
assert rf_compat.framework == "sklearn"
assert rf_compat.model_type == "RandomForestClassifier"

gb_compat = bridge.check_compatibility(gb, "sklearn")
assert gb_compat.compatible is True

lr_compat = bridge.check_compatibility(lr, "sklearn")
assert lr_compat.compatible is True

# Unknown framework
unknown_compat = bridge.check_compatibility(rf, "unknown_framework")
assert unknown_compat.compatible is False
assert unknown_compat.confidence == "unsupported"

# ── 4. export() — sklearn GradientBoosting ───────────────────────────

schema = ModelSignature(
    input_schema=FeatureSchema(
        name="export_test",
        features=[
            FeatureField(name="a", dtype="float64"),
            FeatureField(name="b", dtype="float64"),
            FeatureField(name="c", dtype="float64"),
        ],
        entity_id_column="entity_id",
    ),
    output_columns=["prediction"],
    output_dtypes=["float64"],
    model_type="classifier",
)

with tempfile.TemporaryDirectory() as tmpdir:
    output_path = Path(tmpdir) / "gb_model.onnx"

    result = bridge.export(
        gb,
        "sklearn",
        schema=schema,
        output_path=output_path,
    )

    assert isinstance(result, OnnxExportResult)
    assert result.success is True
    assert result.onnx_status == "success"
    assert result.onnx_path == output_path
    assert output_path.exists()
    assert result.model_size_bytes == output_path.stat().st_size
    assert result.export_time_seconds > 0
    assert result.error_message is None

    # ── 5. validate() — numerical correctness ───────────────────────
    # A successful export only means that a file was written.  It does not
    # mean the file gives the right answers.  validate() runs the original
    # model and the ONNX file on the same rows and compares the predictions.

    validation = bridge.validate(gb, output_path, X_train, tolerance=1e-4)

    assert isinstance(validation, OnnxValidationResult)
    assert validation.valid is True
    assert validation.max_diff <= 1e-4
    assert validation.mean_diff <= 1e-4
    assert validation.n_samples == 8

    # validate() catches a wrong file.  Here we compare the ridge model with
    # the classifier's file.
    mismatch = bridge.validate(ridge, output_path, X_train)
    assert mismatch.valid is False
    assert mismatch.max_diff > 1e-4
    assert mismatch.notes is not None

    # ── 6. Export other sklearn models, and validate each one ────────

    lr_path = Path(tmpdir) / "lr_model.onnx"
    lr_result = bridge.export(lr, "sklearn", schema=schema, output_path=lr_path)
    assert lr_result.success is True
    assert bridge.validate(lr, lr_path, X_train).valid is True

    ridge_path = Path(tmpdir) / "ridge_model.onnx"
    ridge_result = bridge.export(
        ridge, "sklearn", schema=schema, output_path=ridge_path
    )
    assert ridge_result.success is True
    assert bridge.validate(ridge, ridge_path, X_train).valid is True

    # The random forest is the reason to always validate.  Its export
    # succeeds, but the file is wrong.  With onnxruntime 1.26.0 or 1.27.0
    # (this course installs 1.27.0) and skl2onnx 1.20.0, a two-class random
    # forest gives wrong labels for many rows.  onnxruntime 1.24.4 and 1.25.1
    # do not have this fault; there, only rows where the trees vote exactly
    # 50/50 can differ.
    #
    # Only ship a file that passes validate().  Otherwise serve the original
    # model with runtime="pickle" (see 13_inference_server.py).
    rf_path = Path(tmpdir) / "rf_model.onnx"
    rf_result = bridge.export(rf, "sklearn", schema=schema, output_path=rf_path)
    assert rf_result.success is True

    rf_validation = bridge.validate(rf, rf_path, X_train)
    # If this line fails on your machine, you probably have an onnxruntime
    # version that runs forests correctly.
    assert rf_validation.valid is False
    assert rf_validation.max_diff == 1.0  # At least one label flipped
    print("  Random forest: export succeeded, validation failed. Do not ship it.")

# ── 7. export() — infer n_features from model ────────────────────────

with tempfile.TemporaryDirectory() as tmpdir:
    auto_path = Path(tmpdir) / "auto.onnx"

    # Without schema, OnnxBridge infers from model.n_features_in_
    auto_result = bridge.export(
        gb,
        "sklearn",
        output_path=auto_path,
    )

    assert auto_result.success is True  # model has n_features_in_ = 3

# ── 8. export() — unsupported framework ──────────────────────────────

with tempfile.TemporaryDirectory() as tmpdir:
    unsupported_result = bridge.export(
        rf,
        "unknown_framework",
        output_path=Path(tmpdir) / "unsupported.onnx",
        n_features=3,
    )

    assert unsupported_result.success is False
    assert unsupported_result.onnx_status == "skipped"
    assert unsupported_result.error_message is not None

# ── 9. export() — cannot determine features ──────────────────────────


class BareModel:
    """Model without n_features_in_ attribute."""

    pass


with tempfile.TemporaryDirectory() as tmpdir:
    bare_result = bridge.export(
        BareModel(),
        "sklearn",
        output_path=Path(tmpdir) / "bare.onnx",
        # No schema, no n_features -> should fail
    )

    assert bare_result.success is False
    assert bare_result.onnx_status == "failed"
    assert "features" in bare_result.error_message.lower()

# ── 10. export() with explicit n_features ─────────────────────────────

with tempfile.TemporaryDirectory() as tmpdir:
    explicit_result = bridge.export(
        gb,
        "sklearn",
        n_features=3,
        output_path=Path(tmpdir) / "explicit.onnx",
    )

    assert explicit_result.success is True

# ── 11. export() returns result, never raises ─────────────────────────
# On failure, export() returns OnnxExportResult with success=False.
# It does not raise exceptions, so always check result.success yourself.

with tempfile.TemporaryDirectory() as tmpdir:
    # Even with bad parameters, export returns a result
    bad_result = bridge.export(
        "not_a_model",
        "sklearn",
        n_features=3,
        output_path=Path(tmpdir) / "bad.onnx",
    )
    assert isinstance(bad_result, OnnxExportResult)
    assert bad_result.success is False

print("PASS: 05-ml/14_onnx_bridge")
