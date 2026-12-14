"""
Enterprise Retail Demand Intelligence — FastAPI Operational Backend.

Implements:
- Fail-closed production security startup check
- OpenTelemetry distributed tracing (FastAPI + SQLAlchemy instrumentation)
- Sliding-window rate limiting & structured JSON error envelopes
- Four-tier RBAC (`viewer`, `analyst`, `model_reviewer`, `administrator`)
- All 16 required operational, MLOps, forecasting, simulation, and monitoring endpoint suites
"""

from __future__ import annotations

import json
import time
import uuid
from collections import Counter
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Query, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from opentelemetry import trace
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from opentelemetry.instrumentation.sqlalchemy import SQLAlchemyInstrumentor
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from sqlalchemy import func, select, text
from sqlalchemy.orm import Session

import backend.app.db.session as db_session
from backend.app.core.config import get_settings
from backend.app.core.security import (
    AuthenticatedPrincipal,
    get_current_principal,
    issue_jwt_token,
    rate_limiter,
    record_audit_event,
    require_min_role,
)
from backend.app.db.models import (
    AuditEvent,
    BackgroundJob,
    DataQualityReportRecord,
    ForecastPrediction,
    InventorySimulationRecord,
    ModelPromotionHistory,
    ModelVersionRecord,
    MonitoringSnapshot,
)
from backend.app.schemas import (
    DatasetIngestionRequest,
    FeatureGenerationRequest,
    ForecastGenerationRequest,
    InventorySimulationRequest,
    JobAcceptedResponse,
    ModelPromotionRequest,
    ModelRollbackRequest,
    TokenRequest,
    TokenResponse,
    TrainingJobRequest,
)
from backend.app.services.lifecycle_service import (
    bootstrap_operational_db_from_results,
    compute_and_persist_monitoring,
    promote_model_version,
    rollback_champion_model,
)
from inventory_simulation.simulator import InventorySimulationAssumptions, run_inventory_simulation_suite
from workers.job_runner import enqueue_background_job

_TELEMETRY_STATS: dict[str, Any] = {
    "started_at_utc": datetime.now(UTC).isoformat(),
    "request_count": 0,
    "error_count": 0,
    "status_codes": Counter(),
    "total_latency_ms": 0.0,
}
_OTEL_INITIALIZED = False


def _configure_opentelemetry() -> None:
    global _OTEL_INITIALIZED
    if _OTEL_INITIALIZED:
        return
    settings = get_settings()
    if settings.otel_traces_enabled:
        resource = Resource.create({"service.name": settings.otel_service_name, "deployment.environment": settings.app_env})
        provider = TracerProvider(resource=resource)
        trace.set_tracer_provider(provider)
        try:
            SQLAlchemyInstrumentor().instrument(engine=db_session.engine)
        except Exception:
            pass
    _OTEL_INITIALIZED = True


@asynccontextmanager
async def lifespan(_app: FastAPI):
    settings = get_settings()
    settings.validate_startup_security()
    _configure_opentelemetry()
    repo_root = Path(settings.repo_root)
    try:
        db_session.Base.metadata.create_all(bind=db_session.engine)
        with db_session.SessionLocal() as db:
            bootstrap_operational_db_from_results(db, repo_root)
    except Exception as exc:
        print(f"[startup] Operational DB bootstrap note: {exc}")
    yield


app = FastAPI(
    title="Enterprise Retail Demand Intelligence API",
    version="1.0.0",
    description="Retail Demand Forecasting, PySpark/Delta Medallion Governance, MLflow Lifecycle, and Stochastic Inventory Simulation API",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000", "*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

try:
    FastAPIInstrumentor.instrument_app(app)
except Exception:
    pass


@app.middleware("http")
async def observability_and_rate_limit_middleware(request: Request, call_next):
    corr_id = request.headers.get("X-Correlation-ID") or uuid.uuid4().hex[:16]
    request.state.correlation_id = corr_id
    t0 = time.perf_counter()

    # Skip rate limiting for liveness/readiness probes
    if not request.url.path.startswith("/health/"):
        settings = get_settings()
        client_host = request.client.host if request.client else "local"
        role_hint = request.headers.get("X-Demo-User") or client_host
        try:
            rate_limiter.check_or_raise(
                client_key=f"{client_host}:{role_hint}",
                limit_per_minute=settings.api_rate_limit_per_minute,
            )
        except HTTPException as exc:
            _TELEMETRY_STATS["request_count"] += 1
            _TELEMETRY_STATS["error_count"] += 1
            _TELEMETRY_STATS["status_codes"][str(exc.status_code)] += 1
            detail = exc.detail if isinstance(exc.detail, dict) else {"error_code": "HTTP_ERROR", "message": str(exc.detail)}
            return JSONResponse(
                status_code=exc.status_code,
                content={**detail, "correlation_id": corr_id},
                headers={"X-Correlation-ID": corr_id},
            )

    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    _TELEMETRY_STATS["request_count"] += 1
    _TELEMETRY_STATS["total_latency_ms"] += elapsed_ms
    _TELEMETRY_STATS["status_codes"][str(response.status_code)] += 1
    if response.status_code >= 400:
        _TELEMETRY_STATS["error_count"] += 1
    response.headers["X-Correlation-ID"] = corr_id
    response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.2f}"
    return response


@app.exception_handler(HTTPException)
async def structured_http_exception_handler(request: Request, exc: HTTPException):
    corr_id = getattr(request.state, "correlation_id", None)
    if isinstance(exc.detail, dict):
        payload = {
            "error_code": exc.detail.get("error_code", f"HTTP_{exc.status_code}"),
            "message": exc.detail.get("message", "Request failed."),
            "correlation_id": corr_id,
            "details": {k: v for k, v in exc.detail.items() if k not in ("error_code", "message")} or None,
        }
    else:
        payload = {
            "error_code": f"HTTP_{exc.status_code}",
            "message": str(exc.detail),
            "correlation_id": corr_id,
            "details": None,
        }
    return JSONResponse(status_code=exc.status_code, content=payload)


@app.exception_handler(RequestValidationError)
async def structured_validation_exception_handler(request: Request, exc: RequestValidationError):
    corr_id = getattr(request.state, "correlation_id", None)
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={
            "error_code": "VALIDATION_ERROR",
            "message": "Request payload failed schema validation.",
            "correlation_id": corr_id,
            "details": {"errors": exc.errors()},
        },
    )


@app.exception_handler(Exception)
async def structured_unhandled_exception_handler(request: Request, _exc: Exception):
    corr_id = getattr(request.state, "correlation_id", None)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "error_code": "INTERNAL_SERVER_ERROR",
            "message": "An unexpected server error occurred. Internal credentials and stack traces are redacted.",
            "correlation_id": corr_id,
            "details": None,
        },
    )


def _read_json_if_exists(path: Path) -> dict[str, Any]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


# ---------------------------------------------------------------------------
# 1. Liveness & Readiness
# ---------------------------------------------------------------------------
@app.get("/health/live", tags=["Health"])
def health_live() -> dict[str, Any]:
    return {
        "status": "alive",
        "service": get_settings().app_name,
        "environment": get_settings().app_env,
        "timestamp_utc": datetime.now(UTC).isoformat(),
    }


@app.get("/health/ready", tags=["Health"])
def health_ready(db: Session = Depends(db_session.get_db)) -> dict[str, Any]:
    try:
        db.execute(text("SELECT 1"))
        champ = (
            db.execute(select(ModelVersionRecord).where(ModelVersionRecord.is_production_default.is_(True)))
            .scalars()
            .first()
        )
        return {
            "status": "ready",
            "database": "connected",
            "active_champion_model": champ.version_tag if champ else None,
            "timestamp_utc": datetime.now(UTC).isoformat(),
        }
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "error_code": "DATABASE_UNAVAILABLE",
                "message": f"Operational database readiness check failed: {type(exc).__name__}",
            },
        ) from exc


# ---------------------------------------------------------------------------
# 2. Authentication & RBAC Introspection
# ---------------------------------------------------------------------------
@app.post("/api/v1/auth/token", response_model=TokenResponse, tags=["Authentication"])
def issue_dev_or_service_token(req: TokenRequest) -> TokenResponse:
    settings = get_settings()
    if settings.app_env.lower() == "production":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={
                "error_code": "TOKEN_ISSUER_DISABLED_IN_PROD",
                "message": "Local token issuance is disabled in production; present external IdP JWT.",
            },
        )
    token = issue_jwt_token(username=req.username, role=req.role)
    return TokenResponse(
        access_token=token,
        username=req.username,
        role=req.role,
        expires_in_minutes=settings.jwt_access_token_expire_minutes,
    )


@app.get("/api/v1/auth/me", tags=["Authentication"])
def get_me(principal: AuthenticatedPrincipal = Depends(get_current_principal)) -> dict[str, Any]:
    return {
        "username": principal.username,
        "role": principal.role,
        "auth_mechanism": principal.auth_mechanism,
    }


# ---------------------------------------------------------------------------
# 3. Executive Overview & Product/Store Historical Sales Catalog
# ---------------------------------------------------------------------------
@app.get("/api/v1/executive/overview", tags=["Executive & Catalog"])
def get_executive_overview(
    _principal: AuthenticatedPrincipal = Depends(require_min_role("viewer")),
    db: Session = Depends(db_session.get_db),
) -> dict[str, Any]:
    settings = get_settings()
    results_root = Path(settings.results_root)
    manifest = _read_json_if_exists(results_root / "dataset_manifest.json")
    medallion = _read_json_if_exists(results_root / "medallion_metrics.json")
    comp = _read_json_if_exists(results_root / "model_comparison.json")

    champ = (
        db.execute(select(ModelVersionRecord).where(ModelVersionRecord.is_production_default.is_(True)))
        .scalars()
        .first()
    )
    latest_inv = (
        db.execute(select(InventorySimulationRecord).order_by(InventorySimulationRecord.created_at.desc()))
        .scalars()
        .first()
    )
    latest_mon = (
        db.execute(select(MonitoringSnapshot).order_by(MonitoringSnapshot.created_at.desc()))
        .scalars()
        .first()
    )
    total_forecasts = db.execute(select(func.count(ForecastPrediction.id))).scalar() or 0
    recent_jobs = (
        db.execute(select(BackgroundJob).order_by(BackgroundJob.created_at.desc()).limit(8))
        .scalars()
        .all()
    )

    return {
        "project_identity": {
            "name": "Enterprise Retail Demand Intelligence",
            "domain": "Multi-store retail & front-of-store consumables supply chain planning",
            "independence_disclaimer": (
                "Independent engineering implementation on public M5 retail data. "
                "Observed sales do not establish unconstrained demand during shelf stockouts, "
                "and inventory replenishment figures are explicitly simulated."
            ),
        },
        "dataset_summary": manifest.get("processed_modeling_cohort", {}),
        "medallion_summary": {
            "execution_environment": medallion.get("execution_environment", "local_pyspark_delta"),
            "dataset_version": medallion.get("dataset_version"),
            "total_elapsed_seconds": medallion.get("total_medallion_elapsed_seconds"),
            "silver_valid_rows": medallion.get("silver", {}).get("silver_valid_rows"),
            "quarantined_rows": medallion.get("silver", {}).get("quarantined_rows_total"),
            "gold_feature_rows": medallion.get("gold", {}).get("gold_feature_rows"),
            "completeness_ratio": medallion.get("silver", {}).get("data_completeness_ratio"),
        },
        "active_champion": {
            "id": champ.id,
            "version_tag": champ.version_tag,
            "model_name": champ.model_name,
            "stage": champ.stage,
            "validation_metrics": champ.validation_metrics_json,
            "untouched_test_metrics": champ.test_metrics_json,
            "quality_gate": champ.quality_gate_json,
        }
        if champ
        else None,
        "best_baseline_validation_wape": comp.get("best_statistical_baseline_validation_wape"),
        "persisted_forecast_count": int(total_forecasts),
        "latest_inventory_simulation": {
            "is_simulated": True,
            "assumptions": latest_inv.assumptions_json,
            "summary": latest_inv.policy_comparison_json,
        }
        if latest_inv
        else None,
        "latest_monitoring_status": {
            "feature_drift": latest_mon.feature_drift_status,
            "demand_drift": latest_mon.demand_drift_status,
            "performance": latest_mon.performance_status,
            "retraining": latest_mon.retraining_status,
        }
        if latest_mon
        else None,
        "recent_jobs": [
            {
                "id": j.id,
                "job_type": j.job_type,
                "status": j.status,
                "requested_by": j.requested_by,
                "model_execution_ms": j.model_execution_ms,
                "total_execution_ms": j.total_execution_ms,
                "created_at": j.created_at.isoformat(),
            }
            for j in recent_jobs
        ],
    }


@app.get("/api/v1/catalog/series", tags=["Executive & Catalog"])
def list_product_store_catalog(
    store_id: str | None = None,
    cat_id: str | None = None,
    _principal: AuthenticatedPrincipal = Depends(require_min_role("viewer")),
    db: Session = Depends(db_session.get_db),
) -> dict[str, Any]:
    stmt = (
        select(
            ForecastPrediction.series_id,
            ForecastPrediction.item_id,
            ForecastPrediction.cat_id,
            ForecastPrediction.store_id,
        )
        .distinct()
        .order_by(ForecastPrediction.store_id, ForecastPrediction.cat_id, ForecastPrediction.item_id)
    )
    if store_id:
        stmt = stmt.where(ForecastPrediction.store_id == store_id.upper())
    if cat_id:
        stmt = stmt.where(ForecastPrediction.cat_id == cat_id.upper())
    rows = db.execute(stmt).all()

    stores = sorted({r.store_id for r in rows})
    categories = sorted({r.cat_id for r in rows})
    series_list = [
        {"series_id": r.series_id, "item_id": r.item_id, "cat_id": r.cat_id, "store_id": r.store_id}
        for r in rows
    ]
    return {
        "total_series": len(series_list),
        "stores": stores,
        "categories": categories,
        "series": series_list,
    }


@app.get("/api/v1/catalog/historical-sales", tags=["Executive & Catalog"])
def get_historical_sales(
    series_id: str | None = None,
    store_id: str | None = None,
    item_id: str | None = None,
    trailing_days: int = Query(default=180, ge=28, le=1095),
    _principal: AuthenticatedPrincipal = Depends(require_min_role("viewer")),
) -> dict[str, Any]:
    settings = get_settings()
    lakehouse_root = Path(settings.lakehouse_root)
    snaps = sorted((lakehouse_root / "gold_snapshot").glob("demand_features_*.parquet"))
    if not snaps:
        return {"series_id": series_id, "observations": [], "note": "No Gold feature snapshot available yet."}

    df = pd.read_parquet(snaps[-1])
    if series_id:
        sub = df[df["series_id"] == series_id].copy()
    elif store_id and item_id:
        sub = df[(df["store_id"] == store_id.upper()) & (df["item_id"] == item_id.upper())].copy()
    else:
        first_sid = str(df["series_id"].iloc[0])
        sub = df[df["series_id"] == first_sid].copy()

    if sub.empty:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"error_code": "SERIES_NOT_FOUND", "message": "Requested product-store series not found."},
        )

    sub["date"] = pd.to_datetime(sub["event_date"]).dt.strftime("%Y-%m-%d")
    sub = sub.sort_values("date").tail(trailing_days)
    y = sub["sales_qty"].to_numpy(dtype=float)

    records = [
        {
            "date": str(r.date),
            "observed_sales_qty": float(r.sales_qty),
            "sell_price": round(float(r.sell_price), 2),
            "known_promo_flag": int(r.known_promo_flag),
            "snap_active": int(r.snap_active),
            "is_holiday_event": int(r.is_holiday_event),
            "rolling_mean_7": round(float(r.rolling_mean_7), 3),
            "rolling_mean_28": round(float(r.rolling_mean_28), 3),
            "potential_stockout_flag": int(getattr(r, "potential_stockout_or_delist_flag", 0)),
        }
        for r in sub.itertuples(index=False)
    ]

    return {
        "series_id": str(sub["series_id"].iloc[0]),
        "item_id": str(sub["item_id"].iloc[0]),
        "cat_id": str(sub["cat_id"].iloc[0]),
        "dept_id": str(sub["dept_id"].iloc[0]),
        "store_id": str(sub["store_id"].iloc[0]),
        "state_id": str(sub["state_id"].iloc[0]),
        "is_intermittent_series": bool(int(sub["is_intermittent_series"].iloc[-1]) == 1),
        "trailing_days_returned": len(records),
        "summary_stats": {
            "mean_daily_sales": round(float(y.mean()), 3),
            "max_daily_sales": float(y.max()),
            "zero_sales_day_rate": round(float((y == 0).mean()), 4),
            "promo_day_count": int(sub["known_promo_flag"].sum()),
        },
        "censoring_note": "Observed point-of-sale units; zero-sale days may include unobserved shelf stockouts.",
        "observations": records,
    }


# ---------------------------------------------------------------------------
# 4. Dataset Ingestion, Data Quality & Feature Generation
# ---------------------------------------------------------------------------
@app.post(
    "/api/v1/datasets/ingest",
    response_model=JobAcceptedResponse,
    status_code=status.HTTP_202_ACCEPTED,
    tags=["Data Engineering"],
)
def trigger_dataset_ingestion(
    req: DatasetIngestionRequest,
    principal: AuthenticatedPrincipal = Depends(require_min_role("administrator")),
    db: Session = Depends(db_session.get_db),
) -> JobAcceptedResponse:
    job, replay = enqueue_background_job(
        db=db,
        job_type="INGESTION",
        requested_by=principal.username,
        requested_role=principal.role,
        params={"dataset_mode": req.dataset_mode, "dataset_version": req.dataset_version},
        idempotency_key=req.idempotency_key,
    )
    record_audit_event(db, principal, "DATASET_INGEST_ENQUEUE", "background_job", job.id, "ALLOWED", req.model_dump())
    return JobAcceptedResponse(
        job_id=job.id,
        job_type=job.job_type,
        status=job.status,
        idempotent_replay=replay,
        message="Medallion Bronze/Silver/Gold ingestion job queued for asynchronous worker execution.",
    )


@app.get("/api/v1/data-quality/report", tags=["Data Engineering"])
def get_data_quality_report(
    _principal: AuthenticatedPrincipal = Depends(require_min_role("viewer")),
    db: Session = Depends(db_session.get_db),
) -> dict[str, Any]:
    settings = get_settings()
    results_root = Path(settings.results_root)
    manifest = _read_json_if_exists(results_root / "dataset_manifest.json")
    medallion = _read_json_if_exists(results_root / "medallion_metrics.json")

    rec = (
        db.execute(select(DataQualityReportRecord).order_by(DataQualityReportRecord.created_at.desc()))
        .scalars()
        .first()
    )
    dq_payload = rec.report_json if rec else _read_json_if_exists(results_root / "data_quality_report.json")
    return {
        "data_quality": dq_payload,
        "dataset_manifest": manifest,
        "medallion_pipeline_metrics": medallion,
    }


@app.post(
    "/api/v1/features/generate",
    response_model=JobAcceptedResponse,
    status_code=status.HTTP_202_ACCEPTED,
    tags=["Data Engineering"],
)
def trigger_feature_generation(
    req: FeatureGenerationRequest,
    principal: AuthenticatedPrincipal = Depends(require_min_role("administrator")),
    db: Session = Depends(db_session.get_db),
) -> JobAcceptedResponse:
    job, replay = enqueue_background_job(
        db=db,
        job_type="FEATURE_GENERATION",
        requested_by=principal.username,
        requested_role=principal.role,
        params=req.model_dump(),
        idempotency_key=req.idempotency_key,
    )
    record_audit_event(db, principal, "FEATURE_GEN_ENQUEUE", "background_job", job.id, "ALLOWED", req.model_dump())
    return JobAcceptedResponse(
        job_id=job.id,
        job_type=job.job_type,
        status=job.status,
        idempotent_replay=replay,
        message="Gold Delta feature generation job queued for worker execution.",
    )


# ---------------------------------------------------------------------------
# 5. Async Training Jobs & Job Status
# ---------------------------------------------------------------------------
@app.post(
    "/api/v1/training/jobs",
    response_model=JobAcceptedResponse,
    status_code=status.HTTP_202_ACCEPTED,
    tags=["Training & MLOps"],
)
def create_training_job(
    req: TrainingJobRequest,
    principal: AuthenticatedPrincipal = Depends(require_min_role("administrator")),
    db: Session = Depends(db_session.get_db),
) -> JobAcceptedResponse:
    job, replay = enqueue_background_job(
        db=db,
        job_type="TRAINING",
        requested_by=principal.username,
        requested_role=principal.role,
        params=req.model_dump(),
        idempotency_key=req.idempotency_key,
    )
    record_audit_event(db, principal, "TRAINING_JOB_ENQUEUE", "background_job", job.id, "ALLOWED", req.model_dump())
    return JobAcceptedResponse(
        job_id=job.id,
        job_type=job.job_type,
        status=job.status,
        idempotent_replay=replay,
        message="Asynchronous model training & rolling-origin backtesting job queued without blocking API thread.",
    )


@app.get("/api/v1/training/jobs", tags=["Training & MLOps"])
def list_jobs(
    job_type: str | None = None,
    limit: int = Query(default=30, ge=1, le=200),
    _principal: AuthenticatedPrincipal = Depends(require_min_role("viewer")),
    db: Session = Depends(db_session.get_db),
) -> dict[str, Any]:
    stmt = select(BackgroundJob).order_by(BackgroundJob.created_at.desc()).limit(limit)
    if job_type:
        stmt = stmt.where(BackgroundJob.job_type == job_type.upper())
    jobs = db.execute(stmt).scalars().all()
    return {
        "count": len(jobs),
        "jobs": [
            {
                "id": j.id,
                "job_type": j.job_type,
                "status": j.status,
                "requested_by": j.requested_by,
                "requested_role": j.requested_role,
                "idempotency_key": j.idempotency_key,
                "params": j.params_json,
                "result": j.result_json,
                "error_message": j.error_message,
                "model_execution_ms": j.model_execution_ms,
                "total_execution_ms": j.total_execution_ms,
                "created_at": j.created_at.isoformat(),
                "started_at": j.started_at.isoformat() if j.started_at else None,
                "completed_at": j.completed_at.isoformat() if j.completed_at else None,
            }
            for j in jobs
        ],
    }


@app.get("/api/v1/training/jobs/{job_id}", tags=["Training & MLOps"])
def get_job_status(
    job_id: str,
    _principal: AuthenticatedPrincipal = Depends(require_min_role("viewer")),
    db: Session = Depends(db_session.get_db),
) -> dict[str, Any]:
    j = db.get(BackgroundJob, job_id)
    if not j:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"error_code": "JOB_NOT_FOUND", "message": f"Background job '{job_id}' not found."},
        )
    return {
        "id": j.id,
        "job_type": j.job_type,
        "status": j.status,
        "requested_by": j.requested_by,
        "requested_role": j.requested_role,
        "params": j.params_json,
        "result": j.result_json,
        "error_message": j.error_message,
        "model_execution_ms": j.model_execution_ms,
        "total_execution_ms": j.total_execution_ms,
        "created_at": j.created_at.isoformat(),
        "started_at": j.started_at.isoformat() if j.started_at else None,
        "completed_at": j.completed_at.isoformat() if j.completed_at else None,
    }


# ---------------------------------------------------------------------------
# 6. Model Comparison, Segmented Analysis & Experiment History
# ---------------------------------------------------------------------------
@app.get("/api/v1/models/comparison", tags=["Forecasting & Evaluation"])
def get_model_comparison(
    _principal: AuthenticatedPrincipal = Depends(require_min_role("viewer")),
) -> dict[str, Any]:
    results_root = Path(get_settings().results_root)
    comp = _read_json_if_exists(results_root / "model_comparison.json")
    seg = _read_json_if_exists(results_root / "segmented_metrics.json")
    return {
        "comparison": comp,
        "segmented_diagnostics": seg,
        "historical_synthetic_reference_experiment": {
            "description": "Prior historical synthetic reference experiment (Section 15) — included strictly as context for accuracy-vs-bias governance.",
            "observations": 21900,
            "series_count": 60,
            "days": 365,
            "baseline_wape": 0.2504,
            "ml_wape": 0.1495,
            "baseline_mae": 12.97,
            "ml_mae": 7.74,
            "baseline_rmse": 19.90,
            "ml_rmse": 10.56,
            "baseline_bias": -0.0341,
            "ml_bias": -0.1111,
            "lesson_enforced": "Lower WAPE accompanied by -11.11% systematic underforecasting triggers stockouts; our platform enforces a mandatory >= -8.0% signed bias gate.",
        },
    }


@app.get("/api/v1/experiments/history", tags=["Training & MLOps"])
def get_experiment_history(
    _principal: AuthenticatedPrincipal = Depends(require_min_role("viewer")),
    db: Session = Depends(db_session.get_db),
) -> dict[str, Any]:
    results_root = Path(get_settings().results_root)
    comp = _read_json_if_exists(results_root / "model_comparison.json")
    unsucc = _read_json_if_exists(results_root / "unsuccessful_experiments.json")
    models = db.execute(select(ModelVersionRecord).order_by(ModelVersionRecord.created_at.asc())).scalars().all()
    return {
        "mlflow_tracking_uri": comp.get("mlflow_tracking_uri"),
        "mlflow_experiment_name": comp.get("mlflow_experiment_name"),
        "git_commit": comp.get("git_commit"),
        "dependency_versions": comp.get("dependency_versions", {}),
        "registered_experiments": [
            {
                "id": m.id,
                "version_tag": m.version_tag,
                "model_name": m.model_name,
                "model_family": m.model_family,
                "mlflow_run_id": m.mlflow_run_id,
                "dataset_version": m.dataset_version,
                "feature_set_hash": m.feature_set_hash,
                "git_commit": m.git_commit,
                "stage": m.stage,
                "is_production_default": m.is_production_default,
                "quality_gate_passed": m.quality_gate_passed,
                "quality_gate": m.quality_gate_json,
                "hyperparameters": m.hyperparameters_json,
                "validation_metrics": m.validation_metrics_json,
                "test_metrics": m.test_metrics_json,
                "training_seconds": m.training_seconds,
                "created_at": m.created_at.isoformat(),
            }
            for m in models
        ],
        "preserved_unsuccessful_experiments": unsucc.get("experiments", []),
    }


# ---------------------------------------------------------------------------
# 7. Batch Forecast Generation & Forecast Retrieval
# ---------------------------------------------------------------------------
@app.post(
    "/api/v1/forecasts/generate",
    response_model=JobAcceptedResponse,
    status_code=status.HTTP_202_ACCEPTED,
    tags=["Forecasting & Evaluation"],
)
def trigger_batch_forecast_generation(
    req: ForecastGenerationRequest,
    principal: AuthenticatedPrincipal = Depends(require_min_role("analyst")),
    db: Session = Depends(db_session.get_db),
) -> JobAcceptedResponse:
    job, replay = enqueue_background_job(
        db=db,
        job_type="BATCH_INFERENCE",
        requested_by=principal.username,
        requested_role=principal.role,
        params=req.model_dump(),
        idempotency_key=req.idempotency_key,
    )
    record_audit_event(db, principal, "BATCH_FORECAST_ENQUEUE", "background_job", job.id, "ALLOWED", req.model_dump())
    return JobAcceptedResponse(
        job_id=job.id,
        job_type=job.job_type,
        status=job.status,
        idempotent_replay=replay,
        message="Idempotent batch forecast generation job queued for asynchronous worker execution.",
    )


@app.get("/api/v1/forecasts", tags=["Forecasting & Evaluation"])
def retrieve_forecasts(
    series_id: str | None = None,
    store_id: str | None = None,
    item_id: str | None = None,
    cat_id: str | None = None,
    model_version_id: str | None = None,
    forecast_origin: str | None = None,
    limit: int = Query(default=280, ge=1, le=5000),
    _principal: AuthenticatedPrincipal = Depends(require_min_role("viewer")),
    db: Session = Depends(db_session.get_db),
) -> dict[str, Any]:
    target_mv_id = model_version_id
    if not target_mv_id:
        champ = (
            db.execute(select(ModelVersionRecord).where(ModelVersionRecord.is_production_default.is_(True)))
            .scalars()
            .first()
        )
        if champ:
            target_mv_id = champ.id

    stmt = select(ForecastPrediction)
    if target_mv_id:
        stmt = stmt.where(ForecastPrediction.model_version_id == target_mv_id)
    if series_id:
        stmt = stmt.where(ForecastPrediction.series_id == series_id)
    if store_id:
        stmt = stmt.where(ForecastPrediction.store_id == store_id.upper())
    if item_id:
        stmt = stmt.where(ForecastPrediction.item_id == item_id.upper())
    if cat_id:
        stmt = stmt.where(ForecastPrediction.cat_id == cat_id.upper())
    if forecast_origin:
        stmt = stmt.where(ForecastPrediction.forecast_origin == forecast_origin)

    stmt = stmt.order_by(ForecastPrediction.series_id, ForecastPrediction.horizon_days).limit(limit)
    rows = db.execute(stmt).scalars().all()

    tot_actual = sum(r.actual_sales for r in rows if r.actual_sales is not None)
    tot_pred = sum(r.point_forecast for r in rows if r.actual_sales is not None)
    tot_ae = sum(abs(r.point_forecast - r.actual_sales) for r in rows if r.actual_sales is not None)
    realized_count = sum(1 for r in rows if r.actual_sales is not None)

    slice_summary = {
        "returned_rows": len(rows),
        "realized_rows": realized_count,
        "slice_wape": round(tot_ae / tot_actual, 5) if (realized_count > 0 and tot_actual > 1e-9) else None,
        "slice_signed_bias": round((tot_pred - tot_actual) / tot_actual, 5)
        if (realized_count > 0 and tot_actual > 1e-9)
        else None,
        "slice_mae": round(tot_ae / realized_count, 4) if realized_count > 0 else None,
    }

    return {
        "summary": slice_summary,
        "predictions": [
            {
                "series_id": r.series_id,
                "item_id": r.item_id,
                "cat_id": r.cat_id,
                "store_id": r.store_id,
                "forecast_origin": r.forecast_origin,
                "horizon_days": r.horizon_days,
                "target_date": r.target_date,
                "point_forecast": r.point_forecast,
                "lower_p10": r.lower_p10,
                "upper_p90": r.upper_p90,
                "actual_sales": r.actual_sales,
                "signed_error": round(r.point_forecast - r.actual_sales, 4) if r.actual_sales is not None else None,
                "model_version_id": r.model_version_id,
                "model_name": r.model_name,
                "batch_job_id": r.batch_job_id,
                "execution_ts": r.execution_ts.isoformat(),
            }
            for r in rows
        ],
    }


# ---------------------------------------------------------------------------
# 8. Stochastic Inventory Simulation
# ---------------------------------------------------------------------------
@app.get("/api/v1/inventory/simulations/latest", tags=["Inventory Simulation"])
def get_latest_inventory_simulation(
    _principal: AuthenticatedPrincipal = Depends(require_min_role("viewer")),
    db: Session = Depends(db_session.get_db),
) -> dict[str, Any]:
    results_root = Path(get_settings().results_root)
    file_sim = _read_json_if_exists(results_root / "inventory_simulation_results.json")
    latest = (
        db.execute(select(InventorySimulationRecord).order_by(InventorySimulationRecord.created_at.desc()))
        .scalars()
        .first()
    )
    if not latest:
        return file_sim or {"is_simulated": True, "note": "No inventory simulation executed yet."}

    return {
        "simulation_id": latest.id,
        "is_simulated": True,
        "simulation_disclaimer": (
            "SIMULATED INVENTORY OUTCOMES ONLY — driven by explicitly parameterized synthetic replenishment, "
            "lead-time, holding, and shortage cost assumptions. Never claim as real retailer cost savings."
        ),
        "dataset_version": latest.dataset_version,
        "requested_by": latest.requested_by,
        "created_at": latest.created_at.isoformat(),
        "synthetic_assumptions": latest.assumptions_json,
        **latest.policy_comparison_json,
        "sensitivity_analysis_grid": latest.sensitivity_grid_json or file_sim.get("sensitivity_analysis_grid", []),
    }


@app.post("/api/v1/inventory/simulate", tags=["Inventory Simulation"])
def execute_interactive_inventory_simulation(
    req: InventorySimulationRequest,
    principal: AuthenticatedPrincipal = Depends(require_min_role("analyst")),
    db: Session = Depends(db_session.get_db),
) -> dict[str, Any]:
    settings = get_settings()
    artifacts_root = Path(settings.artifacts_root)
    preds_files = sorted(artifacts_root.glob("test_predictions_*.parquet"))
    if not preds_files:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={"error_code": "PREDICTIONS_UNAVAILABLE", "message": "Run backtest/forecasting pipeline first."},
        )

    preds_df = pd.read_parquet(preds_files[-1])
    if req.store_id:
        preds_df = preds_df[preds_df["store_id"] == req.store_id.upper()].copy()
    if req.cat_id:
        preds_df = preds_df[preds_df["cat_id"] == req.cat_id.upper()].copy()
    if preds_df.empty:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"error_code": "EMPTY_SIMULATION_COHORT", "message": "No series matched store/category filter."},
        )

    assumptions = InventorySimulationAssumptions(
        lead_time_days=req.lead_time_days,
        review_period_days=req.review_period_days,
        starting_inventory_days_of_supply=req.starting_inventory_days_of_supply,
        target_cycle_service_level_z=req.target_cycle_service_level_z,
        unit_holding_cost_per_day=req.unit_holding_cost_per_day,
        unit_shortage_penalty_per_unit=req.unit_shortage_penalty_per_unit,
        fixed_order_cost=req.fixed_order_cost,
        demand_shock_cv=req.demand_shock_cv,
        monte_carlo_scenarios=req.monte_carlo_scenarios,
        random_seed=req.random_seed,
    )
    sim_out = run_inventory_simulation_suite(
        preds_df=preds_df,
        assumptions=assumptions,
        run_sensitivity_grid=req.run_sensitivity_grid,
    )

    champ = (
        db.execute(select(ModelVersionRecord).where(ModelVersionRecord.is_production_default.is_(True)))
        .scalars()
        .first()
    )
    rec = InventorySimulationRecord(
        dataset_version=champ.dataset_version if champ else "active_cohort",
        model_version_id=champ.id if champ else None,
        is_simulated=True,
        assumptions_json=sim_out["synthetic_assumptions"],
        policy_comparison_json={
            "policy_comparison": sim_out["policy_comparison"],
            "headline_ml_vs_baseline_comparison": sim_out["headline_ml_vs_baseline_comparison"],
        },
        sensitivity_grid_json=sim_out["sensitivity_analysis_grid"],
        requested_by=principal.username,
    )
    db.add(rec)
    db.commit()
    record_audit_event(db, principal, "INVENTORY_SIMULATION_RUN", "inventory_simulation", rec.id, "ALLOWED")
    sim_out["simulation_id"] = rec.id
    return sim_out


# ---------------------------------------------------------------------------
# 9. Model Registry, Controlled Promotion & Rollback
# ---------------------------------------------------------------------------
@app.get("/api/v1/models/registry", tags=["Model Registry & Governance"])
def get_model_registry(
    _principal: AuthenticatedPrincipal = Depends(require_min_role("viewer")),
    db: Session = Depends(db_session.get_db),
) -> dict[str, Any]:
    versions = db.execute(select(ModelVersionRecord).order_by(ModelVersionRecord.created_at.asc())).scalars().all()
    history = (
        db.execute(select(ModelPromotionHistory).order_by(ModelPromotionHistory.created_at.desc()).limit(50))
        .scalars()
        .all()
    )
    id_to_tag = {v.id: v.version_tag for v in versions}
    return {
        "models": [
            {
                "id": v.id,
                "version_tag": v.version_tag,
                "model_name": v.model_name,
                "model_family": v.model_family,
                "stage": v.stage,
                "is_production_default": v.is_production_default,
                "quality_gate_passed": v.quality_gate_passed,
                "quality_gate": v.quality_gate_json,
                "dataset_version": v.dataset_version,
                "frozen_test_sha256": v.frozen_test_sha256,
                "feature_set_hash": v.feature_set_hash,
                "git_commit": v.git_commit,
                "mlflow_run_id": v.mlflow_run_id,
                "artifact_sha256": v.artifact_sha256,
                "validation_metrics": v.validation_metrics_json,
                "test_metrics": v.test_metrics_json,
                "training_seconds": v.training_seconds,
                "created_at": v.created_at.isoformat(),
            }
            for v in versions
        ],
        "promotion_history": [
            {
                "id": h.id,
                "action": h.action,
                "previous_model_version_id": h.previous_model_version_id,
                "previous_version_tag": id_to_tag.get(h.previous_model_version_id or "", None),
                "new_model_version_id": h.new_model_version_id,
                "new_version_tag": id_to_tag.get(h.new_model_version_id, h.new_model_version_id),
                "actor": h.actor,
                "actor_role": h.actor_role,
                "reason": h.reason,
                "created_at": h.created_at.isoformat(),
            }
            for h in history
        ],
    }


@app.post("/api/v1/models/promote", tags=["Model Registry & Governance"])
def promote_model(
    req: ModelPromotionRequest,
    principal: AuthenticatedPrincipal = Depends(require_min_role("model_reviewer")),
    db: Session = Depends(db_session.get_db),
) -> dict[str, Any]:
    return promote_model_version(
        db=db,
        model_version_id=req.model_version_id,
        reason=req.reason,
        principal=principal,
    )


@app.post("/api/v1/models/rollback", tags=["Model Registry & Governance"])
def rollback_model(
    req: ModelRollbackRequest,
    principal: AuthenticatedPrincipal = Depends(require_min_role("model_reviewer")),
    db: Session = Depends(db_session.get_db),
) -> dict[str, Any]:
    return rollback_champion_model(
        db=db,
        target_model_version_id=req.target_model_version_id,
        reason=req.reason,
        principal=principal,
    )


# ---------------------------------------------------------------------------
# 10. Monitoring, Drift & System Operational Metrics
# ---------------------------------------------------------------------------
@app.get("/api/v1/monitoring/summary", tags=["Monitoring & Drift"])
def get_monitoring_summary(
    simulate_unarrived_actuals: bool = Query(default=False),
    _principal: AuthenticatedPrincipal = Depends(require_min_role("viewer")),
    db: Session = Depends(db_session.get_db),
) -> dict[str, Any]:
    settings = get_settings()
    if simulate_unarrived_actuals:
        return compute_and_persist_monitoring(
            db=db, repo_root=Path(settings.repo_root), simulate_unarrived_actuals=True
        )

    latest = (
        db.execute(select(MonitoringSnapshot).order_by(MonitoringSnapshot.created_at.desc()))
        .scalars()
        .first()
    )
    if latest:
        return latest.snapshot_json
    return compute_and_persist_monitoring(
        db=db, repo_root=Path(settings.repo_root), simulate_unarrived_actuals=False
    )


@app.post("/api/v1/monitoring/evaluate", tags=["Monitoring & Drift"])
def trigger_monitoring_evaluation(
    simulate_unarrived_actuals: bool = Query(default=False),
    principal: AuthenticatedPrincipal = Depends(require_min_role("analyst")),
    db: Session = Depends(db_session.get_db),
) -> dict[str, Any]:
    res = compute_and_persist_monitoring(
        db=db,
        repo_root=Path(get_settings().repo_root),
        simulate_unarrived_actuals=simulate_unarrived_actuals,
    )
    record_audit_event(
        db,
        principal,
        "MONITORING_EVALUATE",
        "monitoring_snapshot",
        "active",
        "ALLOWED",
        {"simulate_unarrived_actuals": simulate_unarrived_actuals},
    )
    return res


@app.get("/api/v1/system/metrics", tags=["System & Observability"])
def get_system_metrics(
    _principal: AuthenticatedPrincipal = Depends(require_min_role("viewer")),
    db: Session = Depends(db_session.get_db),
) -> dict[str, Any]:
    req_count = max(1, int(_TELEMETRY_STATS["request_count"]))
    queued_jobs = (
        db.execute(select(func.count(BackgroundJob.id)).where(BackgroundJob.status == "QUEUED")).scalar() or 0
    )
    failed_jobs = (
        db.execute(select(func.count(BackgroundJob.id)).where(BackgroundJob.status == "FAILED")).scalar() or 0
    )
    fc_count = db.execute(select(func.count(ForecastPrediction.id))).scalar() or 0
    mv_count = db.execute(select(func.count(ModelVersionRecord.id))).scalar() or 0
    recent_audits = (
        db.execute(select(AuditEvent).order_by(AuditEvent.created_at.desc()).limit(25)).scalars().all()
    )
    batch_rep = _read_json_if_exists(Path(get_settings().results_root) / "batch_inference_report.json")

    return {
        "service": get_settings().app_name,
        "environment": get_settings().app_env,
        "opentelemetry_enabled": get_settings().otel_traces_enabled,
        "started_at_utc": _TELEMETRY_STATS["started_at_utc"],
        "http_telemetry": {
            "total_requests": _TELEMETRY_STATS["request_count"],
            "total_errors": _TELEMETRY_STATS["error_count"],
            "mean_latency_ms": round(_TELEMETRY_STATS["total_latency_ms"] / req_count, 3),
            "status_code_distribution": dict(_TELEMETRY_STATS["status_codes"]),
        },
        "database_and_worker_state": {
            "registered_model_versions": int(mv_count),
            "persisted_forecast_rows": int(fc_count),
            "queued_worker_jobs": int(queued_jobs),
            "failed_worker_jobs": int(failed_jobs),
            "latest_batch_inference": batch_rep,
        },
        "recent_audit_events": [
            {
                "id": a.id,
                "actor": a.actor,
                "actor_role": a.actor_role,
                "action": a.action,
                "resource_type": a.resource_type,
                "resource_id": a.resource_id,
                "outcome": a.outcome,
                "details": a.details_json,
                "created_at": a.created_at.isoformat(),
            }
            for a in recent_audits
        ],
    }
