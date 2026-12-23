# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
# ════════════════════════════════════════════════════════════════════════
# Kailash SDK Textbook — ML / DriftMonitor
# ════════════════════════════════════════════════════════════════════════
# OBJECTIVE: Detect feature drift using PSI and KS-test, monitor
#            performance degradation, and configure scheduled monitoring.
#            Covers set_reference_data(), check_drift(),
#            check_performance(), schedule_monitoring(), and DriftSpec.
# LEVEL: Intermediate
# PARITY: Python-only (kailash-ml has no Rust counterpart)
# VALIDATES: DriftMonitor, DriftReport, DriftSpec, FeatureDriftResult,
#            PerformanceDegradationReport — set_reference_data(),
#            check_drift(), check_performance(), get_drift_history(),
#            schedule_monitoring(), start_scheduler(), list_schedules(),
#            cancel_schedule(), stop_scheduler()
#
# Run: uv run python textbook/python/05-ml/12_drift_monitor.py
# ════════════════════════════════════════════════════════════════════════
"""

from __future__ import annotations

import asyncio
from datetime import timedelta

import polars as pl

from kailash.db.connection import ConnectionManager
from kailash_ml import DriftMonitor
from kailash_ml.drift import DriftReport, FeatureDriftResult
from kailash_ml.engines.drift_monitor import (
    DriftSpec,
    PerformanceDegradationReport,
)
from kailash_ml.errors import ReferenceNotFoundError, TenantRequiredError


async def main() -> None:
    # ── 1. Set up ConnectionManager + DriftMonitor ──────────────────────
    # Give the monitor its own database.  Do not share one database between
    # a ModelRegistry and a DriftMonitor: both create a table named
    # _kml_drift_reports, with different columns, and check_drift() fails
    # if the registry's table is there first.
    #
    # tenant_id is required.  It names the team or customer that owns the
    # data, and one monitor only ever sees the data of its own tenant.

    conn = ConnectionManager("sqlite:///:memory:")
    await conn.initialize()

    # "finally" at the end closes the connection even if a step fails.  An
    # open connection can stop a program from exiting.
    try:
        monitor = DriftMonitor(
            conn,
            tenant_id="textbook",
            psi_threshold=0.2,  # PSI > 0.2 triggers drift alert
            ks_threshold=0.05,  # KS p-value < 0.05 triggers drift alert
            performance_threshold=0.1,  # Absolute metric degradation threshold
        )
        assert isinstance(monitor, DriftMonitor)

        # ── 2. Create reference data (training distribution) ─────────────────

        reference_df = pl.DataFrame(
            {
                "age": [25.0 + (i % 50) for i in range(500)],
                "income": [30000.0 + i * 100.0 for i in range(500)],
                "tenure": [float(1 + i % 24) for i in range(500)],
            }
        )

        # ── 3. set_reference_data() — store the reference distribution ───────

        await monitor.set_reference_data(
            model_name="churn_model",
            reference_data=reference_df,
            feature_columns=["age", "income", "tenure"],
        )

        # ── 4. check_drift() — no drift (same distribution) ──────────────────

        # New data drawn from the same distribution: a random sample of 300 rows.
        # The first 300 rows would NOT do.  Income rises from row to row here, so
        # they would contain only low incomes, and that is real drift.
        stable_df = reference_df.sample(300, seed=7)

        report = await monitor.check_drift("churn_model", stable_df)

        assert isinstance(report, DriftReport)
        assert report.model_name == "churn_model"
        assert len(report.feature_results) == 3
        assert report.sample_size_reference == 500
        assert report.sample_size_current == 300
        assert report.checked_at is not None
        assert report.reference_set_at is not None

        # Each feature has drift statistics
        for fr in report.feature_results:
            assert isinstance(fr, FeatureDriftResult)
            assert fr.psi >= 0.0
            assert fr.ks_statistic >= 0.0
            assert 0.0 <= fr.ks_pvalue <= 1.0
            assert fr.drift_type == "none"
            # Numeric columns also get a Jensen-Shannon distance (jsd)
            assert fr.statistics_used == ["jsd", "ks", "psi"]
            assert fr.jsd is not None

        # Stable data does not trigger drift
        assert report.overall_drift_detected is False
        assert report.overall_severity == "none"
        assert report.drifted_features == []

        # ── 5. check_drift() — significant drift (shifted distribution) ──────

        # Dramatically different distribution
        drifted_df = pl.DataFrame(
            {
                "age": [80.0 + (i % 10) for i in range(300)],  # Much older
                "income": [150000.0 + i * 500.0 for i in range(300)],  # Much higher
                "tenure": [float(50 + i % 5) for i in range(300)],  # Much longer
            }
        )

        drift_report = await monitor.check_drift("churn_model", drifted_df)

        assert drift_report.overall_drift_detected is True
        assert drift_report.overall_severity == "severe"
        assert drift_report.drifted_features == ["age", "income", "tenure"]

        # PSI is far above the 0.2 threshold for every shifted feature
        for fr in drift_report.feature_results:
            assert fr.psi > 0.2

        # ── 6. get_drift_history() — stored reports ──────────────────────────

        history = await monitor.get_drift_history("churn_model", limit=10)
        assert isinstance(history, list)
        assert len(history) == 2  # drifted check first, then the stable one
        assert history[0]["overall_severity"] == "severe"
        assert history[1]["overall_severity"] == "none"

        # ── 7. check_performance() — no baseline stored yet ──────────────────
        # First call stores current metrics as the baseline.

        predictions = pl.DataFrame({"pred": [0, 1, 0, 1, 0, 1, 0, 1, 0, 1]})
        actuals = pl.DataFrame({"actual": [0, 1, 0, 1, 0, 1, 0, 1, 0, 1]})

        perf_report = await monitor.check_performance(
            "churn_model",
            predictions,
            actuals,
        )

        assert isinstance(perf_report, PerformanceDegradationReport)
        assert perf_report.model_name == "churn_model"
        assert isinstance(perf_report.baseline_metrics, dict)
        assert isinstance(perf_report.current_metrics, dict)
        assert "accuracy" in perf_report.current_metrics
        assert perf_report.current_metrics["accuracy"] == 1.0  # Perfect predictions
        assert perf_report.degraded is False

        # ── 8. check_performance() — with degradation ────────────────────────

        # Provide explicit baseline showing higher performance
        degraded_preds = pl.DataFrame({"pred": [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]})
        degraded_actuals = pl.DataFrame({"actual": [0, 1, 0, 1, 0, 1, 0, 1, 0, 1]})

        degraded_report = await monitor.check_performance(
            "churn_model",
            degraded_preds,
            degraded_actuals,
            baseline_metrics={"accuracy": 0.95, "f1": 0.93},
        )

        assert degraded_report.degraded is True
        assert degraded_report.degradation["accuracy"] > 0  # Positive = degraded

        # ── 9. DriftSpec — what to do when a scheduled check finds drift ─────
        # on_drift_detected is an async function.  The scheduler calls it with
        # the report.  This is where you would send an alert or start retraining.

        alerts: list[DriftReport] = []
        alert_sent = asyncio.Event()

        async def alert_team(found: DriftReport) -> None:
            alerts.append(found)
            alert_sent.set()

        spec = DriftSpec(on_drift_detected=alert_team)

        # DriftSpec also has feature_columns, psi_threshold and ks_threshold
        # fields.  The scheduler in this version does not apply them.  Set the
        # thresholds on the DriftMonitor (step 1) and choose the columns in
        # set_reference_data() (step 3).

        # ── 10. schedule_monitoring() + start_scheduler() ────────────────────
        # schedule_monitoring() saves the schedule in the database and returns
        # its id.  Nothing runs until start_scheduler() starts the worker that
        # looks for schedules that are due.  A new schedule is due at once.

        async def get_current_data() -> pl.DataFrame:
            return drifted_df

        schedule_id = await monitor.schedule_monitoring(
            model_name="churn_model",
            interval=timedelta(hours=1),
            data_fn=get_current_data,
            spec=spec,
        )

        schedules = await monitor.list_schedules(model_name="churn_model")
        assert [s["schedule_id"] for s in schedules] == [schedule_id]
        assert schedules[0]["interval_seconds"] == 3600
        assert schedules[0]["enabled"] is True

        await monitor.start_scheduler(poll_interval=0.05)
        await asyncio.wait_for(alert_sent.wait(), timeout=30)
        await monitor.stop_scheduler()  # Always stop the worker before you exit

        assert len(alerts) == 1  # The next check is an hour away
        assert alerts[0].overall_severity == "severe"
        assert len(await monitor.get_drift_history("churn_model")) == 3

        # ── 11. cancel_schedule() — turn a schedule off ──────────────────────

        assert await monitor.cancel_schedule(schedule_id) is True
        assert await monitor.list_schedules(model_name="churn_model") == []

        # The row stays in the database, marked as disabled
        all_rows = await monitor.list_schedules(enabled_only=False)
        assert all_rows[0]["enabled"] is False

        # Cancelling an unknown id returns False
        assert await monitor.cancel_schedule("no-such-schedule") is False

        # ── 12. Serialization round-trips ────────────────────────────────────

        # FeatureDriftResult
        fdr_dict = drift_report.feature_results[0].to_dict()
        fdr_restored = FeatureDriftResult.from_dict(fdr_dict)
        assert fdr_restored.feature_name == drift_report.feature_results[0].feature_name
        assert fdr_restored.psi == drift_report.feature_results[0].psi

        # DriftReport
        dr_dict = drift_report.to_dict()
        dr_restored = DriftReport.from_dict(dr_dict)
        assert dr_restored.model_name == drift_report.model_name
        assert dr_restored.overall_drift_detected == drift_report.overall_drift_detected
        assert len(dr_restored.feature_results) == len(drift_report.feature_results)

        # PerformanceDegradationReport
        pdr_dict = degraded_report.to_dict()
        pdr_restored = PerformanceDegradationReport.from_dict(pdr_dict)
        assert pdr_restored.degraded == degraded_report.degraded

        # DriftSpec
        # A function cannot be saved as data, so the callback is lost.  Set it
        # again after you load a spec.
        ds_restored = DriftSpec.from_dict(spec.to_dict())
        assert ds_restored.on_drift_detected is None

        # ── 13. Edge case: check_drift without reference ─────────────────────

        try:
            await monitor.check_drift("no_reference_model", stable_df)
            assert False, "Should raise ReferenceNotFoundError"
        except ReferenceNotFoundError as e:
            assert "no reference" in str(e).lower()

        # ── 14. Edge case: schedule without reference ────────────────────────

        try:
            await monitor.schedule_monitoring(
                "no_reference_model",
                timedelta(seconds=60),
                get_current_data,
            )
            assert False, "Should raise ValueError"
        except ValueError as e:
            assert "no reference" in str(e).lower()

        # ── 15. Edge case: too-short monitoring interval ─────────────────────

        try:
            await monitor.schedule_monitoring(
                "churn_model",
                timedelta(seconds=0),
                get_current_data,
            )
            assert False, "Should raise ValueError for interval < 1s"
        except ValueError:
            pass  # Expected

        # ── 16. Edge case: non-finite threshold values ───────────────────────

        try:
            DriftMonitor(conn, tenant_id="textbook", psi_threshold=float("nan"))
            assert False, "Should reject NaN threshold"
        except ValueError:
            pass  # Expected

        try:
            DriftMonitor(conn, tenant_id="textbook", ks_threshold=float("inf"))
            assert False, "Should reject Inf threshold"
        except ValueError:
            pass  # Expected

        # ── 17. Edge case: empty tenant_id ───────────────────────────────────

        try:
            DriftMonitor(conn, tenant_id="")
            assert False, "Should reject an empty tenant_id"
        except TenantRequiredError:
            pass  # Expected

    finally:
        # ── 18. Clean up ─────────────────────────────────────────────────────
        await conn.close()

    print("PASS: 05-ml/12_drift_monitor")


asyncio.run(main())
