"""
Relational Operational Data Model (PostgreSQL 16 / SQLAlchemy 2.0).
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import JSON, Boolean, DateTime, Float, Index, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from backend.app.db.session import Base


def utc_now() -> datetime:
    return datetime.now(UTC)


class DatasetRun(Base):
    __tablename__ = "dataset_runs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    dataset_version: Mapped[str] = mapped_column(String(120), index=True)
    dataset_mode: Mapped[str] = mapped_column(String(64))
    manifest_sha256: Mapped[str] = mapped_column(String(128))
    bronze_rows: Mapped[int] = mapped_column(Integer, default=0)
    silver_rows: Mapped[int] = mapped_column(Integer, default=0)
    gold_rows: Mapped[int] = mapped_column(Integer, default=0)
    quarantine_rows: Mapped[int] = mapped_column(Integer, default=0)
    completeness_ratio: Mapped[float] = mapped_column(Float, default=1.0)
    elapsed_seconds: Mapped[float] = mapped_column(Float, default=0.0)
    throughput_rows_per_sec: Mapped[float] = mapped_column(Float, default=0.0)
    summary_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class DataQualityReportRecord(Base):
    __tablename__ = "data_quality_reports"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    dataset_version: Mapped[str] = mapped_column(String(120), index=True)
    completeness_ratio: Mapped[float] = mapped_column(Float)
    duplicate_rate: Mapped[float] = mapped_column(Float)
    price_imputed_rate: Mapped[float] = mapped_column(Float)
    quarantined_rows: Mapped[int] = mapped_column(Integer)
    breakdown_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    report_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class BackgroundJob(Base):
    __tablename__ = "background_jobs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    job_type: Mapped[str] = mapped_column(String(64), index=True)
    status: Mapped[str] = mapped_column(String(32), index=True, default="QUEUED")
    requested_by: Mapped[str] = mapped_column(String(120))
    requested_role: Mapped[str] = mapped_column(String(64))
    idempotency_key: Mapped[str | None] = mapped_column(String(160), unique=True, nullable=True)
    params_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    result_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    model_execution_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    total_execution_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class ModelVersionRecord(Base):
    __tablename__ = "model_versions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    version_tag: Mapped[str] = mapped_column(String(48), unique=True, index=True)
    model_name: Mapped[str] = mapped_column(String(120), index=True)
    model_family: Mapped[str] = mapped_column(String(64))
    dataset_version: Mapped[str] = mapped_column(String(120))
    frozen_test_sha256: Mapped[str] = mapped_column(String(128))
    feature_set_hash: Mapped[str] = mapped_column(String(64))
    git_commit: Mapped[str] = mapped_column(String(64))
    mlflow_run_id: Mapped[str] = mapped_column(String(120))
    artifact_path: Mapped[str | None] = mapped_column(String(512), nullable=True)
    artifact_sha256: Mapped[str | None] = mapped_column(String(128), nullable=True)
    hyperparameters_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    validation_metrics_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    test_metrics_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    segmented_metrics_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    quality_gate_passed: Mapped[bool] = mapped_column(Boolean, default=False)
    quality_gate_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    stage: Mapped[str] = mapped_column(String(32), index=True, default="CANDIDATE")  # BASELINE | CANDIDATE | CHAMPION | ARCHIVED | REJECTED
    is_production_default: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    training_seconds: Mapped[float] = mapped_column(Float, default=0.0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class ModelPromotionHistory(Base):
    __tablename__ = "model_promotions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    action: Mapped[str] = mapped_column(String(32), index=True)  # PROMOTE | ROLLBACK | REJECT_BLOCKED
    previous_model_version_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    new_model_version_id: Mapped[str] = mapped_column(String(36), index=True)
    actor: Mapped[str] = mapped_column(String(120))
    actor_role: Mapped[str] = mapped_column(String(64))
    reason: Mapped[str] = mapped_column(Text)
    gate_snapshot_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class ForecastPrediction(Base):
    __tablename__ = "forecast_predictions"
    __table_args__ = (
        UniqueConstraint(
            "series_id",
            "forecast_origin",
            "target_date",
            "model_version_id",
            name="uq_forecast_idempotent",
        ),
        Index("ix_forecast_store_item_date", "store_id", "item_id", "target_date"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    series_id: Mapped[str] = mapped_column(String(140), index=True)
    item_id: Mapped[str] = mapped_column(String(80), index=True)
    cat_id: Mapped[str] = mapped_column(String(48), index=True)
    store_id: Mapped[str] = mapped_column(String(32), index=True)
    forecast_origin: Mapped[str] = mapped_column(String(16), index=True)
    horizon_days: Mapped[int] = mapped_column(Integer)
    target_date: Mapped[str] = mapped_column(String(16), index=True)
    point_forecast: Mapped[float] = mapped_column(Float)
    lower_p10: Mapped[float] = mapped_column(Float)
    upper_p90: Mapped[float] = mapped_column(Float)
    actual_sales: Mapped[float | None] = mapped_column(Float, nullable=True)
    model_version_id: Mapped[str] = mapped_column(String(36), index=True)
    model_name: Mapped[str] = mapped_column(String(120))
    batch_job_id: Mapped[str] = mapped_column(String(36), index=True)
    execution_ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class InventorySimulationRecord(Base):
    __tablename__ = "inventory_simulation_runs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    dataset_version: Mapped[str] = mapped_column(String(120))
    model_version_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    is_simulated: Mapped[bool] = mapped_column(Boolean, default=True)
    assumptions_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    policy_comparison_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    sensitivity_grid_json: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list)
    requested_by: Mapped[str] = mapped_column(String(120))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class MonitoringSnapshot(Base):
    __tablename__ = "monitoring_snapshots"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    dataset_version: Mapped[str] = mapped_column(String(120))
    active_model_version_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    feature_drift_status: Mapped[str] = mapped_column(String(48))
    demand_drift_status: Mapped[str] = mapped_column(String(48))
    performance_status: Mapped[str] = mapped_column(String(48))
    retraining_status: Mapped[str] = mapped_column(String(64))
    snapshot_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class AuditEvent(Base):
    __tablename__ = "audit_events"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    actor: Mapped[str] = mapped_column(String(120), index=True)
    actor_role: Mapped[str] = mapped_column(String(64))
    action: Mapped[str] = mapped_column(String(120), index=True)
    resource_type: Mapped[str] = mapped_column(String(64))
    resource_id: Mapped[str] = mapped_column(String(120))
    outcome: Mapped[str] = mapped_column(String(32))  # ALLOWED | DENIED | FAILED
    details_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
