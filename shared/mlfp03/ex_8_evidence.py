# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
Evidence that MLFP03 Exercise 8.5 checks, for a machine where 8.3 or 8.4 has
not run yet (a new Colab machine starts empty).

``ensure_evidence`` runs the missing steps for real, each with its own model:
``write_model_card`` measures the model and writes the card as 8.3 does, and
``release_production_model`` gates, registers, promotes and rehearses the
rollback as 8.4 does. Nothing is written without being measured first.
tests/test_saved_results.py checks that both match 8.3 and 8.4.
"""
from __future__ import annotations

import asyncio
import json
import pickle
from datetime import datetime
from typing import Any

import polars as pl

from kailash_ml.engines.model_registry import ModelNotFoundError
from kailash_ml.types import MetricSpec

from shared.mlfp03.ex_8 import (
    BASELINE_PARAMS,
    CARD_EVIDENCE_PATH,
    CARD_PATH,
    COST_FN_SGD,
    COST_FP_SGD,
    DECISION_THRESHOLD,
    PRODUCTION_MODEL_NAME,
    ROLLBACK_PATH,
    card_digest,
    card_matches_evidence,
    conformal_on_test,
    evaluate_classification,
    fairness_report,
    fairness_summary,
    open_registry,
    save_rollback_drill,
    train_calibrated_model,
)


def ensure_evidence(split: dict[str, Any]) -> None:
    """Run the steps of 8.3 and 8.4 whose results are not on this machine."""
    if not (CARD_PATH.exists() and CARD_EVIDENCE_PATH.exists()):
        print(
            "Not found: the model card and measurements that Exercise 8.3 writes. "
            "Measuring the model and writing them now so this notebook works on "
            "its own."
        )
        write_model_card(split)
    elif not card_matches_evidence():
        print(
            f"The model card {CARD_PATH} was not written from the measurements saved "
            "with it, so its gate below will fail. Run Exercise 8.3 again to measure "
            "the model and write a new card."
        )
    elif (
        json.loads(CARD_EVIDENCE_PATH.read_text()).get("decision_threshold")
        != DECISION_THRESHOLD
    ):
        print(
            f"The model card {CARD_PATH} was written for another decision threshold, "
            "so its gate below will fail. Run Exercise 8.3 again to measure the model "
            "at the current threshold and write a new card."
        )
    if not (ROLLBACK_PATH.exists() and asyncio.run(_has_production_model())):
        print(
            "Not found: the production model and rollback drill of Exercise 8.4. "
            "Training, checking and registering the model, then rehearsing the "
            "rollback, now so this notebook works on its own."
        )
        release_production_model(split)


async def _has_production_model() -> bool:
    registry, conn = await open_registry()
    try:
        await registry.get_model(PRODUCTION_MODEL_NAME, stage="production")
    except ModelNotFoundError:
        return False
    finally:
        await conn.close()
    return True


def write_model_card(split: dict[str, Any]) -> None:
    """8.3: train, measure, then write the card and its evidence file."""
    X_train, y_train = split["X_train"], split["y_train"]
    X_test, y_test = split["X_test"], split["y_test"]
    model = train_calibrated_model(X_train, y_train, split["feature_names"])
    y_proba = model.predict_proba(X_test)[:, 1]
    metrics = evaluate_classification(y_test, y_proba, threshold=DECISION_THRESHOLD)
    conformal = conformal_on_test(y_test, y_proba, alpha=0.10)
    group_table = fairness_report(y_test, y_proba, split["test_groups"], DECISION_THRESHOLD)
    fair = fairness_summary(group_table)

    fairness_lines = []
    for row in fair.iter_rows(named=True):
        verdict = "meets" if row["disparate_impact"] >= 0.8 else "FAILS"
        fairness_lines.append(
            f"- **{row['attribute']}**: disparate impact {row['disparate_impact']:.2f} "
            f"({verdict} the four-fifths rule of thumb); TPR gap {row['tpr_gap']:.3f}; "
            f"FPR gap {row['fpr_gap']:.3f}; max |mean prediction − base rate| "
            f"{row['max_calibration_gap']:.3f}"
        )
    group_lines = [
        f"| {r['attribute']} | {r['group']} | {r['n']:,} | {r['base_rate']:.3f} | "
        f"{r['flag_rate']:.3f} | {r['tpr']:.3f} | {r['fpr']:.3f} | {r['mean_pred']:.3f} |"
        for r in group_table.iter_rows(named=True)
    ]
    failing = fair.filter(pl.col("disparate_impact") < 0.8)["attribute"].to_list()

    model_card = f"""
# Model Card: Singapore Credit Default Prediction

## 1. Model Details
- **Model type**: LightGBM classifier ({BASELINE_PARAMS['n_estimators']} trees, max depth
  {BASELINE_PARAMS['max_depth']}) trained with kailash-ml TrainingPipeline, isotonic-calibrated
  with TrainingPipeline.calibrate on a held-out 20% of the training rows
- **Version**: registered as a new version in the exercise registry each run (see 8.4)
- **Date**: {datetime.now().strftime("%Y-%m-%d")}
- **Framework**: kailash-ml (Terrene Foundation), Apache 2.0
- **Contact**: model-risk@example.org

## 2. Intended Use
- **Primary use**: teaching example of default-risk scoring for unsecured
  consumer credit applications in Singapore.
- **Primary users**: credit-risk analysts; an underwriting workflow that
  routes ambiguous applications (conformal set {{0, 1}}) to a human.
- **Out of scope**:
  - Corporate/commercial credit decisions
  - Applicants outside the population the data describes
  - Regulatory capital calculation (needs dedicated PD/LGD/EAD models)
  - Any decision without a human-review path

## 3. Factors
- **Groups evaluated**: race, gender, age band (<30, 30-44, 45-59, 60+)
- **Note**: race, gender and age are MODEL INPUTS in this version.

## 4. Metrics
- **Evaluation measures**: AUC-ROC, AUC-PR, Brier score, log loss; precision,
  recall and F1 at the decision threshold
- **Decision threshold**: flag as likely default when p >= {DECISION_THRESHOLD:.3f}
  (= c_FP / (c_FP + c_FN) with illustrative costs S${COST_FP_SGD:,.0f} / S${COST_FN_SGD:,.0f})
- **Uncertainty**: split-conformal prediction sets at α={conformal['alpha']}
- **Fairness measures**: disparate impact (lowest / highest group flag rate),
  TPR and FPR gaps (equalised odds), per-group calibration gap

## 5. Evaluation Data
- **Source**: the 20% test split of `sg_credit_scoring.parquet` (course dataset)
- **Size**: {X_test.shape[0]:,} applications
- **Preprocessing**: kailash-ml PreprocessingPipeline, ordinal encoding,
  fitted on the training split only (the test split was held out first);
  `customer_id` and the post-outcome `future_default_indicator` removed
- **Motivation / limit**: a seeded RANDOM split, stratified on `default` — it does not test how the
  model performs on future applicants (no time-ordered evaluation)

## 6. Training Data
- **Source**: the 80% training split of the same file
- **Size**: {X_train.shape[0]:,} applications, {X_train.shape[1]} features
- **Target**: binary default ({y_train.mean():.1%} positive rate)

## 7. Quantitative Analyses
### Aggregate (test split)
- **AUC-ROC**: {metrics['auc_roc']:.4f}
- **AUC-PR**: {metrics['auc_pr']:.4f} (a random ranking scores ≈ {y_test.mean():.3f})
- **Brier Score**: {metrics['brier']:.4f} (base-rate forecast: {y_test.mean() * (1 - y_test.mean()):.4f})
- **At threshold {DECISION_THRESHOLD:.3f}**: precision {metrics['precision']:.3f}, recall
  {metrics['recall']:.3f}, F1 {metrics['f1']:.3f}

### Uncertainty Quantification
- **Method**: split conformal prediction (q̂ from half the test split)
- **Coverage**: {conformal['coverage']:.1%} at α={conformal['alpha']} on the other half
- **Guarantee**: P(Y ∈ C(X)) ≥ 1-α on average over applicants (marginal),
  assuming future applicants are exchangeable with the calibration set

### Disaggregated fairness (measured, test split)
{chr(10).join(fairness_lines)}

| attribute | group | n | base rate | flag rate | TPR | FPR | mean p |
|---|---|---|---|---|---|---|---|
{chr(10).join(group_lines)}

## 8. Ethical Considerations
- **Protected attributes as inputs**: race and gender are used by the model;
  that use must be justified or removed (removing them alone does not
  guarantee fairness — proxies remain).
- **Measured disparities**: attributes failing the four-fifths rule of
  thumb: {', '.join(failing) if failing else 'none'}. Compare the base-rate
  column: when groups default at different rates, a calibrated model
  cannot also equalise flag rates and error rates (the impossibility
  result from Exercise 6). Which criterion to prioritise is a policy
  decision for the lender, not a modelling default.
- **Dual use**: outputs MUST NOT be used for marketing segmentation.
- **Contestability**: adverse decisions need reasons an applicant can act
  on (Exercise 6 shows SHAP / LIME explanations) and a human-appeal path.

## 9. Caveats and Recommendations
- **Drift**: re-check inputs with DriftMonitor (8.2); retrain on severe
  input drift or when measured AUC-PR falls below {metrics['auc_pr'] * 0.9:.4f}
  (a 10% degradation floor chosen for this example)
- **Exchangeability**: conformal coverage is void once applicants shift;
  recalibrate q̂ on recent labelled data first
- **Fairness**: re-measure the table above on every retrain
"""

    CARD_PATH.write_text(model_card)
    evidence = {
        "created": datetime.now().isoformat(),
        "card_digest": card_digest(model_card),
        "decision_threshold": DECISION_THRESHOLD,
        "metrics": metrics,
        "conformal": conformal,
        "fairness_summary": fair.to_dicts(),
        "fairness_groups": group_table.to_dicts(),
    }
    CARD_EVIDENCE_PATH.write_text(json.dumps(evidence, indent=2))


def release_production_model(split: dict[str, Any]) -> None:
    """8.4: train, pass the gates, register, promote, rehearse a rollback.

    8.4 also logs the run with ExperimentTracker. 8.5 does not read that
    log, so it is not repeated here.
    """
    X_test, y_test = split["X_test"], split["y_test"]
    model = train_calibrated_model(split["X_train"], split["y_train"], split["feature_names"])
    y_proba = model.predict_proba(X_test)[:, 1]
    metrics = evaluate_classification(y_test, y_proba, threshold=DECISION_THRESHOLD)
    conformal = conformal_on_test(y_test, y_proba, alpha=0.10)
    gates = {
        "AUC-ROC >= 0.7": metrics["auc_roc"] >= 0.70,
        "Brier beats the base-rate forecast": metrics["brier"]
        < float(y_test.mean() * (1 - y_test.mean())),
        "Conformal coverage within 2 pts of target": conformal["coverage"]
        >= 1 - conformal["alpha"] - 0.02,
    }
    failed = [gate for gate, passed in gates.items() if not passed]
    if failed:
        raise RuntimeError(f"Promotion blocked by gates: {failed}")
    asyncio.run(_register_and_rehearse(pickle.dumps(model), metrics, conformal["coverage"]))


async def _register_and_rehearse(
    artifact: bytes, metrics: dict[str, float], coverage: float
) -> None:
    registry, conn = await open_registry()

    async def move(version: int, stage: str, reason: str) -> None:
        await registry.promote_model(PRODUCTION_MODEL_NAME, version, stage, reason=reason)

    try:
        tested = await registry.register_model(
            PRODUCTION_MODEL_NAME,
            artifact,
            metrics=[
                MetricSpec(name="auc_roc", value=metrics["auc_roc"]),
                MetricSpec(name="auc_pr", value=metrics["auc_pr"]),
                MetricSpec(name="brier", value=metrics["brier"], higher_is_better=False),
                MetricSpec(name="conformal_coverage", value=coverage),
            ],
        )
        await move(
            tested.version,
            "production",
            f"AUC-ROC={metrics['auc_roc']:.4f}, Brier={metrics['brier']:.4f}, "
            f"coverage={coverage:.4f}",
        )
        drill = await registry.register_model(PRODUCTION_MODEL_NAME, artifact)
        await move(drill.version, "production", "rollback drill: release")
        await move(tested.version, "staging", "rollback drill: restore")
        await move(tested.version, "production", "rollback drill: restore")

        live = await registry.get_model(PRODUCTION_MODEL_NAME, stage="production")
        versions = await registry.get_model_versions(PRODUCTION_MODEL_NAME)
        if live.version != tested.version:
            raise RuntimeError(
                f"Rollback failed: v{live.version} is live, not the tested v{tested.version}"
            )
        if (drill.version, "archived") not in [(v.version, v.stage) for v in versions]:
            raise RuntimeError(f"Rollback failed: v{drill.version} was not archived")
        if await registry.load_artifact(PRODUCTION_MODEL_NAME, live.version) != artifact:
            raise RuntimeError("Rollback failed: the live model is not the tested model")
        save_rollback_drill(tested.version, drill.version)
    finally:
        await conn.close()
