"""
Model Registry Synchronization, Quality-Gate-Protected Promotion, Rollback & Monitoring Service.
"""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import HTTPException, status
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.app.core.security import AuthenticatedPrincipal, record_audit_event
from backend.app.db.models import (
    BackgroundJob,
    DataQualityReportRecord,
    DatasetRun,
    ForecastPrediction,
    InventorySimulationRecord,
    ModelPromotionHistory,
    ModelVersionRecord,
    MonitoringSnapshot,
)
from evaluation.drift import evaluate_monitoring_and_drift
from forecasting.splits_and_horizons import DIRECT_HORIZON_FEATURES
from models.registry import compute_feature_config_hash


def bootstrap_operational_db_from_results(db: Session, repo_root: Path) -> dict[str, Any]:
    """
    Idempotently synchronizes executed pipeline outputs under `results/` into PostgreSQL operational tables
    so clean container startups immediately expose verified M5 datasets, models, forecasts, and simulations.
    """
    results_root = Path(os.getenv("RESULTS_ROOT", str(repo_root / "results")))
    med_path = results_root / "medallion_metrics.json"
    dq_path = results_root / "data_quality_report.json"
    comp_path = results_root / "model_comparison.json"
    seg_path = results_root / "segmented_metrics.json"
    inv_path = results_root / "inventory_simulation_results.json"
    man_path = results_root / "dataset_manifest.json"

    synced: dict[str, Any] = {"dataset_runs": 0, "models_registered": 0, "simulations_synced": 0}

    manifest_sha = "ci_or_local_manifest"
    if man_path.exists():
        man_data = json.loads(man_path.read_text(encoding="utf-8"))
        raw_files = man_data.get("raw_archive_measurements", {}).get("files", [])
        if raw_files:
            manifest_sha = str(raw_files[0].get("sha256", manifest_sha))

    if med_path.exists():
        med = json.loads(med_path.read_text(encoding="utf-8"))
        ds_ver = med["dataset_version"]
        existing_ds = db.execute(select(DatasetRun).where(DatasetRun.dataset_version == ds_ver)).scalars().first()
        if not existing_ds:
            db.add(
                DatasetRun(
                    dataset_version=ds_ver,
                    dataset_mode=med.get("dataset_mode", "m5_local"),
                    manifest_sha256=manifest_sha,
                    bronze_rows=int(med["bronze"]["tables"]["sales"]["total_rows"]),
                    silver_rows=int(med["silver"]["silver_valid_rows"]),
                    gold_rows=int(med["gold"]["gold_feature_rows"]),
                    quarantine_rows=int(med["silver"]["quarantined_rows_total"]),
                    completeness_ratio=float(med["silver"]["data_completeness_ratio"]),
                    elapsed_seconds=float(med["total_medallion_elapsed_seconds"]),
                    throughput_rows_per_sec=float(med["gold"]["throughput_rows_per_sec"]),
                    summary_json=med,
                )
            )
            synced["dataset_runs"] += 1

    if dq_path.exists():
        dq = json.loads(dq_path.read_text(encoding="utf-8"))
        ds_ver = dq["dataset_version"]
        existing_dq = (
            db.execute(select(DataQualityReportRecord).where(DataQualityReportRecord.dataset_version == ds_ver))
            .scalars()
            .first()
        )
        if not existing_dq:
            db.add(
                DataQualityReportRecord(
                    dataset_version=ds_ver,
                    completeness_ratio=float(dq["data_completeness_ratio"]),
                    duplicate_rate=float(dq["duplicate_rate"]),
                    price_imputed_rate=float(dq["price_imputed_rate"]),
                    quarantined_rows=int(dq["quarantined_rows_total"]),
                    breakdown_json=dq.get("quarantine_breakdown_by_reason", {}),
                    report_json=dq,
                )
            )

    if comp_path.exists():
        comp = json.loads(comp_path.read_text(encoding="utf-8"))
        seg_by_model = (
            json.loads(seg_path.read_text(encoding="utf-8")).get("segmented_by_model", {})
            if seg_path.exists()
            else {}
        )
        ds_ver = comp["dataset_version"]
        frozen_sha = comp["chronological_split_plan"]["frozen_test_sha256"]
        git_sha = comp.get("git_commit", "workspace")
        feat_hash = compute_feature_config_hash(DIRECT_HORIZON_FEATURES)

        for idx, m in enumerate(comp.get("models", []), start=1):
            vtag = f"v{idx}.0-{m['model_name']}"
            existing_mv = (
                db.execute(select(ModelVersionRecord).where(ModelVersionRecord.version_tag == vtag))
                .scalars()
                .first()
            )
            if existing_mv:
                continue

            role = m.get("lifecycle_role", "CANDIDATE")
            if role == "CHAMPION":
                stage = "CHAMPION"
                is_def = True
            elif role == "BASELINE_BENCHMARK":
                stage = "BASELINE"
                is_def = False
            elif role == "APPROVED_CHALLENGER":
                stage = "CANDIDATE"
                is_def = False
            else:
                stage = "REJECTED"
                is_def = False

            art = m.get("artifact") or {}
            mv = ModelVersionRecord(
                version_tag=vtag,
                model_name=m["model_name"],
                model_family=m["model_family"],
                dataset_version=ds_ver,
                frozen_test_sha256=frozen_sha,
                feature_set_hash=feat_hash,
                git_commit=git_sha,
                mlflow_run_id=str(m.get("mlflow_run_id", "local_run")),
                artifact_path=art.get("artifact_path"),
                artifact_sha256=art.get("sha256"),
                hyperparameters_json=m.get("hyperparameters", {}),
                validation_metrics_json=m.get("validation_rolling_origin_multiday_metrics", {}),
                test_metrics_json=m.get("untouched_test_fixed_origin_metrics", {}),
                segmented_metrics_json=seg_by_model.get(m["model_name"], {}),
                quality_gate_passed=bool(m.get("quality_gate", {}).get("gate_passed", False)),
                quality_gate_json=m.get("quality_gate", {}),
                stage=stage,
                is_production_default=is_def,
                training_seconds=float(m.get("training_seconds", 0.0)),
            )
            db.add(mv)
            db.flush()
            synced["models_registered"] += 1

            if is_def:
                db.add(
                    ModelPromotionHistory(
                        action="PROMOTE",
                        previous_model_version_id=None,
                        new_model_version_id=mv.id,
                        actor="system_bootstrap",
                        actor_role="administrator",
                        reason="Initial validation-selected champion passing all WAPE, MASE, and directional bias quality gates.",
                        gate_snapshot_json=mv.quality_gate_json,
                    )
                )

    db.commit()

    champ = (
        db.execute(select(ModelVersionRecord).where(ModelVersionRecord.is_production_default.is_(True)))
        .scalars()
        .first()
    )

    if inv_path.exists():
        inv_data = json.loads(inv_path.read_text(encoding="utf-8"))
        existing_inv = db.execute(select(func.count(InventorySimulationRecord.id))).scalar() or 0
        if existing_inv == 0:
            db.add(
                InventorySimulationRecord(
                    dataset_version=inv_data.get("dataset_version", "m5_cohort_300x1095_v1"),
                    model_version_id=champ.id if champ else None,
                    is_simulated=True,
                    assumptions_json=inv_data.get("synthetic_assumptions", {}),
                    policy_comparison_json={
                        "policy_comparison": inv_data.get("policy_comparison", {}),
                        "headline_ml_vs_baseline_comparison": inv_data.get(
                            "headline_ml_vs_baseline_comparison", {}
                        ),
                    },
                    sensitivity_grid_json=inv_data.get("sensitivity_analysis_grid", []),
                    requested_by="system_bootstrap",
                )
            )
            db.commit()
            synced["simulations_synced"] = 1

    # Seed initial idempotent batch forecast table if empty and champion artifact exists
    existing_fc = db.execute(select(func.count(ForecastPrediction.id))).scalar() or 0
    if existing_fc == 0 and champ and champ.artifact_path and Path(champ.artifact_path).exists():
        from workers.batch_inference import execute_idempotent_batch_inference

        execute_idempotent_batch_inference(
            db=db,
            batch_job_id="bootstrap_batch_v1",
            repo_root=repo_root,
            model_version_id=champ.id,
        )
        synced["initial_batch_seeded"] = True

    return synced


def promote_model_version(
    db: Session,
    model_version_id: str,
    reason: str,
    principal: AuthenticatedPrincipal,
) -> dict[str, Any]:
    """
    Promotes an approved candidate model to `CHAMPION` (`is_production_default=True`).
    STRICT QUALITY GATE GUARDRAIL (Section 17 / TM-04):
    - Baseline models or models with `quality_gate_passed == False` CANNOT become production champion.
    """
    target = db.get(ModelVersionRecord, model_version_id)
    if not target:
        target = (
            db.execute(select(ModelVersionRecord).where(ModelVersionRecord.version_tag == model_version_id))
            .scalars()
            .first()
        )
    if not target:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"error_code": "MODEL_VERSION_NOT_FOUND", "message": f"Model '{model_version_id}' not found."},
        )

    gate_json = target.quality_gate_json or {}
    val_bias = (target.validation_metrics_json or {}).get("signed_bias")

    # Re-verify quality gate & directional bias floor server-side
    bias_violation = val_bias is not None and (val_bias < -0.08 or abs(val_bias) > 0.08)
    if not target.quality_gate_passed or target.stage == "REJECTED" or target.model_family == "statistical_baseline" or bias_violation:
        current_champ = (
            db.execute(select(ModelVersionRecord).where(ModelVersionRecord.is_production_default.is_(True)))
            .scalars()
            .first()
        )
        db.add(
            ModelPromotionHistory(
                action="REJECT_BLOCKED",
                previous_model_version_id=current_champ.id if current_champ else None,
                new_model_version_id=target.id,
                actor=principal.username,
                actor_role=principal.role,
                reason=f"BLOCKED PROMOTION ATTEMPT: {reason}",
                gate_snapshot_json=gate_json,
            )
        )
        record_audit_event(
            db=db,
            principal=principal,
            action="MODEL_PROMOTE_BLOCKED",
            resource_type="model_version",
            resource_id=target.version_tag,
            outcome="DENIED",
            details={"failed_checks": gate_json.get("failed_checks", []), "validation_signed_bias": val_bias},
        )
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "error_code": "MODEL_QUALITY_GATE_FAILED",
                "message": (
                    f"Promotion blocked: '{target.version_tag}' failed mandatory quality/bias gates "
                    f"(failed_checks={gate_json.get('failed_checks', [])}, signed_bias={val_bias})."
                ),
            },
        )

    current_champs = (
        db.execute(select(ModelVersionRecord).where(ModelVersionRecord.is_production_default.is_(True)))
        .scalars()
        .all()
    )
    prev_id = current_champs[0].id if current_champs else None
    for ch in current_champs:
        if ch.id != target.id:
            ch.is_production_default = False
            ch.stage = "ARCHIVED"

    target.stage = "CHAMPION"
    target.is_production_default = True

    promo_entry = ModelPromotionHistory(
        action="PROMOTE",
        previous_model_version_id=prev_id,
        new_model_version_id=target.id,
        actor=principal.username,
        actor_role=principal.role,
        reason=reason,
        gate_snapshot_json=gate_json,
    )
    db.add(promo_entry)
    db.commit()

    record_audit_event(
        db=db,
        principal=principal,
        action="MODEL_PROMOTE",
        resource_type="model_version",
        resource_id=target.version_tag,
        outcome="ALLOWED",
        details={"previous_champion_id": prev_id, "new_champion_id": target.id, "reason": reason},
    )

    return {
        "status": "PROMOTED",
        "previous_champion_id": prev_id,
        "new_champion_id": target.id,
        "new_champion_version_tag": target.version_tag,
        "new_champion_model_name": target.model_name,
        "promoted_by": principal.username,
        "promoted_at_utc": datetime.now(UTC).isoformat(),
    }


def rollback_champion_model(
    db: Session,
    target_model_version_id: str | None,
    reason: str,
    principal: AuthenticatedPrincipal,
) -> dict[str, Any]:
    current_champ = (
        db.execute(select(ModelVersionRecord).where(ModelVersionRecord.is_production_default.is_(True)))
        .scalars()
        .first()
    )
    if not current_champ:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={"error_code": "NO_ACTIVE_CHAMPION", "message": "No active champion exists to roll back from."},
        )

    rollback_target: ModelVersionRecord | None = None
    if target_model_version_id:
        rollback_target = db.get(ModelVersionRecord, target_model_version_id)
        if not rollback_target:
            rollback_target = (
                db.execute(
                    select(ModelVersionRecord).where(ModelVersionRecord.version_tag == target_model_version_id)
                )
                .scalars()
                .first()
            )
    else:
        # Locate most recent prior approved champion from promotion history, or best ARCHIVED/CANDIDATE gate-passing model
        last_promo = (
            db.execute(
                select(ModelPromotionHistory)
                .where(
                    ModelPromotionHistory.action == "PROMOTE",
                    ModelPromotionHistory.new_model_version_id == current_champ.id,
                    ModelPromotionHistory.previous_model_version_id.is_not(None),
                )
                .order_by(ModelPromotionHistory.created_at.desc())
            )
            .scalars()
            .first()
        )
        if last_promo and last_promo.previous_model_version_id:
            rollback_target = db.get(ModelVersionRecord, last_promo.previous_model_version_id)

        if not rollback_target:
            rollback_target = (
                db.execute(
                    select(ModelVersionRecord)
                    .where(
                        ModelVersionRecord.id != current_champ.id,
                        ModelVersionRecord.quality_gate_passed.is_(True),
                    )
                    .order_by(ModelVersionRecord.created_at.desc())
                )
                .scalars()
                .first()
            )

    if not rollback_target or not rollback_target.quality_gate_passed:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "error_code": "NO_VALID_ROLLBACK_TARGET",
                "message": "No prior quality-gate-approved model version available for rollback.",
            },
        )

    prev_champ_id = current_champ.id
    current_champ.is_production_default = False
    current_champ.stage = "ARCHIVED"

    rollback_target.is_production_default = True
    rollback_target.stage = "CHAMPION"

    db.add(
        ModelPromotionHistory(
            action="ROLLBACK",
            previous_model_version_id=prev_champ_id,
            new_model_version_id=rollback_target.id,
            actor=principal.username,
            actor_role=principal.role,
            reason=reason,
            gate_snapshot_json=rollback_target.quality_gate_json,
        )
    )
    db.commit()

    record_audit_event(
        db=db,
        principal=principal,
        action="MODEL_ROLLBACK",
        resource_type="model_version",
        resource_id=rollback_target.version_tag,
        outcome="ALLOWED",
        details={"rolled_back_from": prev_champ_id, "restored_champion": rollback_target.id, "reason": reason},
    )

    return {
        "status": "ROLLED_BACK",
        "rolled_back_from_id": prev_champ_id,
        "restored_champion_id": rollback_target.id,
        "restored_champion_version_tag": rollback_target.version_tag,
        "restored_champion_model_name": rollback_target.model_name,
        "rolled_back_by": principal.username,
        "rolled_back_at_utc": datetime.now(UTC).isoformat(),
    }


def compute_and_persist_monitoring(
    db: Session,
    repo_root: Path,
    simulate_unarrived_actuals: bool = False,
) -> dict[str, Any]:
    lakehouse_root = Path(os.getenv("LAKEHOUSE_ROOT", str(repo_root / "data" / "lakehouse")))
    results_root = Path(os.getenv("RESULTS_ROOT", str(repo_root / "results")))

    champ = (
        db.execute(select(ModelVersionRecord).where(ModelVersionRecord.is_production_default.is_(True)))
        .scalars()
        .first()
    )
    ds_ver = champ.dataset_version if champ else "m5_cohort_300x1095_v1"

    snap_candidates = sorted((lakehouse_root / "gold_snapshot").glob("demand_features_*.parquet"))
    snap_path = lakehouse_root / "gold_snapshot" / f"demand_features_{ds_ver}.parquet"
    if not snap_path.exists() and snap_candidates:
        snap_path = snap_candidates[-1]

    if not snap_path.exists():
        return {"status": "NO_GOLD_SNAPSHOT_YET"}

    gold_df = pd.read_parquet(snap_path)
    gold_df["event_date_str"] = pd.to_datetime(gold_df["event_date"]).dt.strftime("%Y-%m-%d")
    unique_dates = sorted(gold_df["event_date_str"].unique().tolist())
    split_cutoff = unique_dates[max(0, len(unique_dates) - 29)]

    ref_df = gold_df[gold_df["event_date_str"] <= split_cutoff]
    cur_df = gold_df[gold_df["event_date_str"] > split_cutoff]

    # Pull latest persisted forecast rows for active champion
    if champ:
        fc_rows = (
            db.execute(
                select(ForecastPrediction).where(ForecastPrediction.model_version_id == champ.id)
            )
            .scalars()
            .all()
        )
    else:
        fc_rows = db.execute(select(ForecastPrediction)).scalars().all()

    if fc_rows:
        preds_df = pd.DataFrame(
            [
                {
                    "series_id": r.series_id,
                    "target_date": r.target_date,
                    "point_forecast": r.point_forecast,
                    "lower_p10": r.lower_p10,
                    "upper_p90": r.upper_p90,
                    "actual_sales": None if simulate_unarrived_actuals else r.actual_sales,
                }
                for r in fc_rows
            ]
        )
    else:
        preds_df = pd.DataFrame(columns=["series_id", "target_date", "point_forecast", "actual_sales"])

    dq_path = results_root / "data_quality_report.json"
    dq_report = json.loads(dq_path.read_text(encoding="utf-8")) if dq_path.exists() else {}

    failed_jobs = (
        db.execute(
            select(func.count(BackgroundJob.id)).where(
                BackgroundJob.job_type == "BATCH_INFERENCE",
                BackgroundJob.status == "FAILED",
            )
        ).scalar()
        or 0
    )
    last_batch_path = results_root / "batch_inference_report.json"
    last_b = json.loads(last_batch_path.read_text(encoding="utf-8")) if last_batch_path.exists() else {}

    report = evaluate_monitoring_and_drift(
        reference_df=ref_df,
        current_feature_df=cur_df,
        predictions_df=preds_df,
        dq_report=dq_report,
        active_model_meta={
            "model_version": champ.version_tag if champ else "unregistered",
            "model_name": champ.model_name if champ else "none",
            "validation_wape": (champ.validation_metrics_json or {}).get("wape") if champ else None,
            "created_at_utc": champ.created_at.isoformat() if champ else None,
        },
        batch_stats={
            "total_batch_ms": last_b.get("total_batch_processing_ms", 0.0),
            "model_execution_ms": last_b.get("model_execution_ms", 0.0),
            "failed_jobs_count": int(failed_jobs),
        },
    )

    db.add(
        MonitoringSnapshot(
            dataset_version=ds_ver,
            active_model_version_id=champ.id if champ else None,
            feature_drift_status=report["feature_drift"]["overall_status"],
            demand_drift_status=report["demand_drift"]["status"],
            performance_status=report["performance_monitoring"]["status"],
            retraining_status=report["retraining_policy"]["policy_status"],
            snapshot_json=report,
        )
    )
    db.commit()

    if not simulate_unarrived_actuals:
        results_root.mkdir(parents=True, exist_ok=True)
        (results_root / "monitoring_drift_report.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
    return report
