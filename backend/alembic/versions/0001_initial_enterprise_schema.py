"""Initial Enterprise Retail Demand Intelligence operational schema.

Revision ID: 0001_initial
Revises:
Create Date: 2026-12-13
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0001_initial"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "dataset_runs",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("dataset_version", sa.String(120), nullable=False, index=True),
        sa.Column("dataset_mode", sa.String(64), nullable=False),
        sa.Column("manifest_sha256", sa.String(128), nullable=False),
        sa.Column("bronze_rows", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("silver_rows", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("gold_rows", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("quarantine_rows", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("completeness_ratio", sa.Float(), nullable=False, server_default="1.0"),
        sa.Column("elapsed_seconds", sa.Float(), nullable=False, server_default="0.0"),
        sa.Column("throughput_rows_per_sec", sa.Float(), nullable=False, server_default="0.0"),
        sa.Column("summary_json", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )

    op.create_table(
        "data_quality_reports",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("dataset_version", sa.String(120), nullable=False, index=True),
        sa.Column("completeness_ratio", sa.Float(), nullable=False),
        sa.Column("duplicate_rate", sa.Float(), nullable=False),
        sa.Column("price_imputed_rate", sa.Float(), nullable=False),
        sa.Column("quarantined_rows", sa.Integer(), nullable=False),
        sa.Column("breakdown_json", sa.JSON(), nullable=False),
        sa.Column("report_json", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )

    op.create_table(
        "background_jobs",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("job_type", sa.String(64), nullable=False, index=True),
        sa.Column("status", sa.String(32), nullable=False, index=True),
        sa.Column("requested_by", sa.String(120), nullable=False),
        sa.Column("requested_role", sa.String(64), nullable=False),
        sa.Column("idempotency_key", sa.String(160), nullable=True, unique=True),
        sa.Column("params_json", sa.JSON(), nullable=False),
        sa.Column("result_json", sa.JSON(), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("model_execution_ms", sa.Float(), nullable=True),
        sa.Column("total_execution_ms", sa.Float(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
    )

    op.create_table(
        "model_versions",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("version_tag", sa.String(48), nullable=False, unique=True, index=True),
        sa.Column("model_name", sa.String(120), nullable=False, index=True),
        sa.Column("model_family", sa.String(64), nullable=False),
        sa.Column("dataset_version", sa.String(120), nullable=False),
        sa.Column("frozen_test_sha256", sa.String(128), nullable=False),
        sa.Column("feature_set_hash", sa.String(64), nullable=False),
        sa.Column("git_commit", sa.String(64), nullable=False),
        sa.Column("mlflow_run_id", sa.String(120), nullable=False),
        sa.Column("artifact_path", sa.String(512), nullable=True),
        sa.Column("artifact_sha256", sa.String(128), nullable=True),
        sa.Column("hyperparameters_json", sa.JSON(), nullable=False),
        sa.Column("validation_metrics_json", sa.JSON(), nullable=False),
        sa.Column("test_metrics_json", sa.JSON(), nullable=False),
        sa.Column("segmented_metrics_json", sa.JSON(), nullable=False),
        sa.Column("quality_gate_passed", sa.Boolean(), nullable=False, server_default=sa.text("false")),
        sa.Column("quality_gate_json", sa.JSON(), nullable=False),
        sa.Column("stage", sa.String(32), nullable=False, index=True),
        sa.Column("is_production_default", sa.Boolean(), nullable=False, server_default=sa.text("false"), index=True),
        sa.Column("training_seconds", sa.Float(), nullable=False, server_default="0.0"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )

    op.create_table(
        "model_promotions",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("action", sa.String(32), nullable=False, index=True),
        sa.Column("previous_model_version_id", sa.String(36), nullable=True),
        sa.Column("new_model_version_id", sa.String(36), nullable=False, index=True),
        sa.Column("actor", sa.String(120), nullable=False),
        sa.Column("actor_role", sa.String(64), nullable=False),
        sa.Column("reason", sa.Text(), nullable=False),
        sa.Column("gate_snapshot_json", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )

    op.create_table(
        "forecast_predictions",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("series_id", sa.String(140), nullable=False, index=True),
        sa.Column("item_id", sa.String(80), nullable=False, index=True),
        sa.Column("cat_id", sa.String(48), nullable=False, index=True),
        sa.Column("store_id", sa.String(32), nullable=False, index=True),
        sa.Column("forecast_origin", sa.String(16), nullable=False, index=True),
        sa.Column("horizon_days", sa.Integer(), nullable=False),
        sa.Column("target_date", sa.String(16), nullable=False, index=True),
        sa.Column("point_forecast", sa.Float(), nullable=False),
        sa.Column("lower_p10", sa.Float(), nullable=False),
        sa.Column("upper_p90", sa.Float(), nullable=False),
        sa.Column("actual_sales", sa.Float(), nullable=True),
        sa.Column("model_version_id", sa.String(36), nullable=False, index=True),
        sa.Column("model_name", sa.String(120), nullable=False),
        sa.Column("batch_job_id", sa.String(36), nullable=False, index=True),
        sa.Column("execution_ts", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint(
            "series_id",
            "forecast_origin",
            "target_date",
            "model_version_id",
            name="uq_forecast_idempotent",
        ),
    )
    op.create_index(
        "ix_forecast_store_item_date",
        "forecast_predictions",
        ["store_id", "item_id", "target_date"],
    )

    op.create_table(
        "inventory_simulation_runs",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("dataset_version", sa.String(120), nullable=False),
        sa.Column("model_version_id", sa.String(36), nullable=True),
        sa.Column("is_simulated", sa.Boolean(), nullable=False, server_default=sa.text("true")),
        sa.Column("assumptions_json", sa.JSON(), nullable=False),
        sa.Column("policy_comparison_json", sa.JSON(), nullable=False),
        sa.Column("sensitivity_grid_json", sa.JSON(), nullable=False),
        sa.Column("requested_by", sa.String(120), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )

    op.create_table(
        "monitoring_snapshots",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("dataset_version", sa.String(120), nullable=False),
        sa.Column("active_model_version_id", sa.String(36), nullable=True),
        sa.Column("feature_drift_status", sa.String(48), nullable=False),
        sa.Column("demand_drift_status", sa.String(48), nullable=False),
        sa.Column("performance_status", sa.String(48), nullable=False),
        sa.Column("retraining_status", sa.String(64), nullable=False),
        sa.Column("snapshot_json", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )

    op.create_table(
        "audit_events",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("actor", sa.String(120), nullable=False, index=True),
        sa.Column("actor_role", sa.String(64), nullable=False),
        sa.Column("action", sa.String(120), nullable=False, index=True),
        sa.Column("resource_type", sa.String(64), nullable=False),
        sa.Column("resource_id", sa.String(120), nullable=False),
        sa.Column("outcome", sa.String(32), nullable=False),
        sa.Column("details_json", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )


def downgrade() -> None:
    op.drop_table("audit_events")
    op.drop_table("monitoring_snapshots")
    op.drop_table("inventory_simulation_runs")
    op.drop_index("ix_forecast_store_item_date", table_name="forecast_predictions")
    op.drop_table("forecast_predictions")
    op.drop_table("model_promotions")
    op.drop_table("model_versions")
    op.drop_table("background_jobs")
    op.drop_table("data_quality_reports")
    op.drop_table("dataset_runs")
