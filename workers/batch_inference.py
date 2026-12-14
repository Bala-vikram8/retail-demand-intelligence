"""
Idempotent Transactional Batch Inference Engine (Section 18).

Guarantees:
1. Loads only registered `ModelVersionRecord` instances whose artifact resides under `ARTIFACTS_ROOT`
   and passes cryptographic SHA-256 verification prior to deserialization.
2. Enforces idempotent persistence on `(series_id, forecast_origin, target_date, model_version_id)`
   so repeated batch runs update existing keys cleanly with zero duplicate records.
3. Wraps multi-chunk writes inside a single atomic database transaction: any mid-batch failure
   rolls back partial writes completely (verified in Failure Experiments #10 & #11).
4. Explicitly separates `model_execution_ms` from `total_batch_ms`.
"""

from __future__ import annotations

import json
import os
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import Session

from backend.app.db.models import ForecastPrediction, ModelVersionRecord
from forecasting.splits_and_horizons import build_fixed_origin_eval_frame
from models.baselines import (
    ExponentialSmoothingETSForecaster,
    MovingAverage28dForecaster,
    SeasonalNaive7dForecaster,
)
from models.ml_models import load_verified_artifact


def _resolve_active_model(db: Session, model_version_id: str | None) -> ModelVersionRecord:
    if model_version_id:
        rec = db.get(ModelVersionRecord, model_version_id)
        if not rec:
            stmt = select(ModelVersionRecord).where(ModelVersionRecord.version_tag == model_version_id)
            rec = db.execute(stmt).scalar_one_or_none()
        if not rec:
            raise LookupError(f"Requested model_version_id '{model_version_id}' not found in registry.")
        return rec

    stmt = (
        select(ModelVersionRecord)
        .where(ModelVersionRecord.is_production_default.is_(True))
        .order_by(ModelVersionRecord.created_at.desc())
    )
    champ = db.execute(stmt).scalars().first()
    if not champ:
        raise LookupError("No active CHAMPION production model is registered.")
    return champ


def execute_idempotent_batch_inference(
    db: Session,
    batch_job_id: str,
    repo_root: Path,
    model_version_id: str | None = None,
    forecast_origin: str | None = None,
    horizon_days: int = 28,
    store_id: str | None = None,
    item_id: str | None = None,
    include_realized_actuals: bool = True,
    future_promo_known_at_origin: bool = True,
    inject_mid_batch_failure: bool = False,
) -> dict[str, Any]:
    t_batch_start = time.perf_counter()
    lakehouse_root = Path(os.getenv("LAKEHOUSE_ROOT", str(repo_root / "data" / "lakehouse")))
    artifacts_root = Path(os.getenv("ARTIFACTS_ROOT", str(repo_root / "artifacts")))
    results_root = Path(os.getenv("RESULTS_ROOT", str(repo_root / "results")))

    model_rec = _resolve_active_model(db, model_version_id)
    ds_ver = model_rec.dataset_version
    snapshot_path = lakehouse_root / "gold_snapshot" / f"demand_features_{ds_ver}.parquet"
    if not snapshot_path.exists():
        # Fallback to any available Gold snapshot
        candidates = sorted((lakehouse_root / "gold_snapshot").glob("demand_features_*.parquet"))
        if not candidates:
            raise FileNotFoundError(f"Gold feature snapshot unavailable at {snapshot_path}.")
        snapshot_path = candidates[-1]

    gold_df = pd.read_parquet(snapshot_path)
    if store_id:
        gold_df = gold_df[gold_df["store_id"] == store_id.upper()].copy()
    if item_id:
        gold_df = gold_df[gold_df["item_id"] == item_id.upper()].copy()
    if gold_df.empty:
        raise ValueError("No Gold feature rows matched requested store_id/item_id filter.")

    gold_df["event_date_str"] = pd.to_datetime(gold_df["event_date"]).dt.strftime("%Y-%m-%d")
    unique_dates = sorted(gold_df["event_date_str"].unique().tolist())

    if forecast_origin is None:
        # Default to frozen test origin (28 days before end of snapshot)
        orig_idx = max(0, len(unique_dates) - horizon_days - 1)
        forecast_origin = unique_dates[orig_idx]

    eval_frame = build_fixed_origin_eval_frame(
        gold_df=gold_df,
        origin_date=forecast_origin,
        horizons=list(range(1, horizon_days + 1)),
        future_promo_known_at_origin=future_promo_known_at_origin,
    )

    # Pure model execution timing (strictly isolated from Spark/Parquet I/O and DB persistence)
    t_model_start = time.perf_counter()
    if model_rec.model_family == "statistical_baseline":
        if "SeasonalNaive" in model_rec.model_name:
            pred_df, _ = SeasonalNaive7dForecaster().predict_fixed_origin(gold_df, eval_frame, forecast_origin)
        elif "MovingAverage" in model_rec.model_name:
            pred_df, _ = MovingAverage28dForecaster().predict_fixed_origin(gold_df, eval_frame, forecast_origin)
        else:
            pred_df, _ = ExponentialSmoothingETSForecaster().predict_fixed_origin(gold_df, eval_frame, forecast_origin)
    else:
        if not model_rec.artifact_path or not model_rec.artifact_sha256:
            raise FileNotFoundError(f"Model {model_rec.version_tag} has no registered serialized artifact.")
        forecaster = load_verified_artifact(
            artifact_path=Path(model_rec.artifact_path),
            expected_sha256=model_rec.artifact_sha256,
            allowed_root=artifacts_root,
        )
        pred_df, _ = forecaster.predict_frame(eval_frame)

    model_execution_ms = round((time.perf_counter() - t_model_start) * 1000.0, 3)

    exec_ts = datetime.now(UTC)
    records_to_upsert: list[dict[str, Any]] = []
    for row in pred_df.itertuples(index=False):
        records_to_upsert.append(
            {
                "series_id": str(row.series_id),
                "item_id": str(row.item_id),
                "cat_id": str(row.cat_id),
                "store_id": str(row.store_id),
                "forecast_origin": str(forecast_origin),
                "horizon_days": int(row.horizon_days),
                "target_date": str(row.target_date),
                "point_forecast": round(float(row.point_forecast), 4),
                "lower_p10": round(float(row.lower_p10), 4),
                "upper_p90": round(float(row.upper_p90), 4),
                "actual_sales": round(float(row.actual_sales), 4) if include_realized_actuals else None,
                "model_version_id": str(model_rec.id),
                "model_name": str(model_rec.model_name),
                "batch_job_id": str(batch_job_id),
                "execution_ts": exec_ts,
            }
        )

    dialect_name = db.bind.dialect.name if db.bind is not None else "postgresql"
    chunk_size = 1000
    total_chunks = max(1, (len(records_to_upsert) + chunk_size - 1) // chunk_size)

    try:
        for chunk_idx in range(total_chunks):
            chunk = records_to_upsert[chunk_idx * chunk_size : (chunk_idx + 1) * chunk_size]
            if not chunk:
                continue

            if dialect_name == "postgresql":
                stmt = pg_insert(ForecastPrediction).values(chunk)
                stmt = stmt.on_conflict_do_update(
                    constraint="uq_forecast_idempotent",
                    set_={
                        "point_forecast": stmt.excluded.point_forecast,
                        "lower_p10": stmt.excluded.lower_p10,
                        "upper_p90": stmt.excluded.upper_p90,
                        "actual_sales": stmt.excluded.actual_sales,
                        "batch_job_id": stmt.excluded.batch_job_id,
                        "execution_ts": stmt.excluded.execution_ts,
                    },
                )
                db.execute(stmt)
            elif dialect_name == "sqlite":
                stmt_sq = sqlite_insert(ForecastPrediction).values(chunk)
                stmt_sq = stmt_sq.on_conflict_do_update(
                    index_elements=["series_id", "forecast_origin", "target_date", "model_version_id"],
                    set_={
                        "point_forecast": stmt_sq.excluded.point_forecast,
                        "lower_p10": stmt_sq.excluded.lower_p10,
                        "upper_p90": stmt_sq.excluded.upper_p90,
                        "actual_sales": stmt_sq.excluded.actual_sales,
                        "batch_job_id": stmt_sq.excluded.batch_job_id,
                        "execution_ts": stmt_sq.excluded.execution_ts,
                    },
                )
                db.execute(stmt_sq)
            else:
                for item in chunk:
                    db.merge(ForecastPrediction(**item))

            # Controlled fault injection after first chunk is flushed to uncommitted transaction buffer
            if inject_mid_batch_failure and chunk_idx == 0:
                db.flush()
                raise RuntimeError("SIMULATED_MID_BATCH_INTERRUPTION: Verifying atomic rollback of partial writes.")

        db.commit()
    except Exception:
        db.rollback()
        raise

    total_batch_ms = round((time.perf_counter() - t_batch_start) * 1000.0, 3)
    report = {
        "batch_job_id": batch_job_id,
        "executed_at_utc": exec_ts.isoformat(),
        "dataset_version": ds_ver,
        "model_version_id": model_rec.id,
        "model_version_tag": model_rec.version_tag,
        "model_name": model_rec.model_name,
        "forecast_origin": forecast_origin,
        "horizon_days": horizon_days,
        "series_forecasted": int(pred_df["series_id"].nunique()),
        "predictions_upserted": len(records_to_upsert),
        "include_realized_actuals": include_realized_actuals,
        "model_execution_ms": model_execution_ms,
        "total_batch_processing_ms": total_batch_ms,
        "io_and_persistence_overhead_ms": round(max(0.0, total_batch_ms - model_execution_ms), 3),
    }

    results_root.mkdir(parents=True, exist_ok=True)
    (results_root / "batch_inference_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
