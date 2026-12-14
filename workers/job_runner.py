"""
Asynchronous Background Job Worker (`workers/job_runner.py`).

Executes long-running data ingestion, Gold feature generation, model training/backtesting,
and batch inference jobs out-of-band so synchronous FastAPI HTTP threads are never blocked.
"""

from __future__ import annotations

import os
import time
import traceback
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.db.models import BackgroundJob
from backend.app.db.session import SessionLocal
from backend.app.services.lifecycle_service import bootstrap_operational_db_from_results
from features.gold_features import run_gold_feature_pipeline
from forecasting.backtest_runner import run_forecasting_benchmark
from pipelines.medallion_orchestrator import run_medallion_pipeline
from pipelines.spark_session import get_spark_session
from workers.batch_inference import execute_idempotent_batch_inference


def enqueue_background_job(
    db: Session,
    job_type: str,
    requested_by: str,
    requested_role: str,
    params: dict[str, Any],
    idempotency_key: str | None = None,
) -> tuple[BackgroundJob, bool]:
    if idempotency_key:
        existing = (
            db.execute(select(BackgroundJob).where(BackgroundJob.idempotency_key == idempotency_key))
            .scalars()
            .first()
        )
        if existing:
            return existing, True

    job = BackgroundJob(
        job_type=job_type,
        status="QUEUED",
        requested_by=requested_by,
        requested_role=requested_role,
        idempotency_key=idempotency_key,
        params_json=params,
    )
    db.add(job)
    db.commit()
    db.refresh(job)
    return job, False


def execute_job_record(db: Session, job: BackgroundJob, repo_root: Path) -> BackgroundJob:
    t0 = time.perf_counter()
    job.status = "RUNNING"
    job.started_at = datetime.now(UTC)
    db.commit()

    params = job.params_json or {}
    try:
        if job.job_type == "INGESTION":
            res = run_medallion_pipeline(
                repo_root=repo_root,
                dataset_mode=params.get("dataset_mode", "m5_local"),
                dataset_version=params.get("dataset_version"),
            )
            bootstrap_operational_db_from_results(db, repo_root)
            job.result_json = res
        elif job.job_type == "FEATURE_GENERATION":
            lakehouse_root = Path(os.getenv("LAKEHOUSE_ROOT", str(repo_root / "data" / "lakehouse")))
            spark = get_spark_session()
            res = run_gold_feature_pipeline(
                spark=spark,
                lakehouse_root=lakehouse_root,
                dataset_version=params.get("dataset_version") or "m5_cohort_300x1095_v1",
                include_schema_evolution_col=bool(params.get("include_schema_evolution_col", False)),
            )
            job.result_json = res
        elif job.job_type == "TRAINING":
            res = run_forecasting_benchmark(
                repo_root=repo_root,
                dataset_version=params.get("dataset_version"),
                fast_mode=bool(params.get("fast_mode", False)),
            )
            bootstrap_operational_db_from_results(db, repo_root)
            job.result_json = {
                "selected_champion_model": res["selected_champion_model"],
                "dataset_version": res["dataset_version"],
                "total_benchmark_elapsed_seconds": res["total_benchmark_elapsed_seconds"],
            }
        elif job.job_type == "BATCH_INFERENCE":
            res = execute_idempotent_batch_inference(
                db=db,
                batch_job_id=job.id,
                repo_root=repo_root,
                model_version_id=params.get("model_version_id"),
                forecast_origin=params.get("forecast_origin"),
                horizon_days=int(params.get("horizon_days", 28)),
                store_id=params.get("store_id"),
                item_id=params.get("item_id"),
                include_realized_actuals=bool(params.get("include_realized_actuals", True)),
                future_promo_known_at_origin=bool(params.get("future_promo_known_at_origin", True)),
            )
            job.model_execution_ms = float(res["model_execution_ms"])
            job.result_json = res
        else:
            raise ValueError(f"Unsupported background job_type: {job.job_type}")

        total_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        job.status = "COMPLETED"
        job.total_execution_ms = total_ms
        job.completed_at = datetime.now(UTC)
        db.commit()
    except Exception as exc:
        db.rollback()
        job = db.get(BackgroundJob, job.id) or job
        job.status = "FAILED"
        job.error_message = f"{type(exc).__name__}: {exc}"
        job.total_execution_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        job.completed_at = datetime.now(UTC)
        db.commit()
        print(f"[worker] Job {job.id} ({job.job_type}) FAILED:\n{traceback.format_exc()}")

    db.refresh(job)
    return job


def claim_and_run_next_job(repo_root: Path) -> bool:
    with SessionLocal() as db:
        dialect = db.bind.dialect.name if db.bind is not None else "postgresql"
        stmt = select(BackgroundJob).where(BackgroundJob.status == "QUEUED").order_by(BackgroundJob.created_at.asc())
        if dialect == "postgresql":
            stmt = stmt.with_for_update(skip_locked=True)
        job = db.execute(stmt.limit(1)).scalars().first()
        if not job:
            return False
        print(f"[worker] Claimed job {job.id} ({job.job_type}) requested by {job.requested_by}")
        execute_job_record(db, job, repo_root)
        return True


def run_worker_loop(poll_interval_sec: float = 2.0) -> None:
    repo_root = Path(os.getenv("REPO_ROOT", str(Path(__file__).resolve().parents[1])))
    print(f"[worker] Enterprise Retail Demand Worker online (repo_root={repo_root})")
    while True:
        try:
            worked = claim_and_run_next_job(repo_root)
            if not worked:
                time.sleep(poll_interval_sec)
        except Exception as exc:
            print(f"[worker] Transient loop warning: {exc}")
            time.sleep(poll_interval_sec)


if __name__ == "__main__":
    run_worker_loop()
