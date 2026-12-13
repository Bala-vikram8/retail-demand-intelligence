# PLANS.md — Phased Implementation & Verification Plan

## Overview
This plan defines the 10 sequential implementation phases, verification gates, and evidence artifacts required to deliver **Enterprise Retail Demand Intelligence** end-to-end as a functioning, tested, containerized enterprise forecasting and inventory optimization platform.

---

## Phase 1: Environment Verification, Dataset Acquisition & SHA-256 Manifest
- **Scope**: Verify Docker Engine, Python 3.12, OpenJDK 17 (PySpark 3.5.3 + Delta Lake 3.2.1), PostgreSQL 16, MLflow 2.17.2, and Node.js/Next.js toolchain. Verify local M5 Forecasting - Accuracy archive (`m5-forecasting-accuracy.zip`), compute SHA-256 hashes, extract a deterministic stratified 300-series × 1,095-day (`328,500` daily observations) cohort, and generate an open-licensed `10,080`-row deterministic CI fixture.
- **Verification Gate**: `data/manifest/dataset_manifest.json` and `data/fixtures/ci_retail/fixture_manifest.json` exist with verified SHA-256 digests; `git status` confirms zero restricted raw M5 files are tracked.

## Phase 2: Engineering Governance & Architecture Specification
- **Scope**: Author `AGENTS.md`, `PLANS.md`, `PROJECT_STATE.md`, `docs/REQUIREMENTS.md`, `docs/ACCEPTANCE_CRITERIA.md`, `docs/DATA_GOVERNANCE.md`, `docs/THREAT_MODEL.md`, and `docs/ARCHITECTURE.md`.
- **Verification Gate**: All governance documents distinguish implemented/executed components, proposed cloud templates, and data/domain non-claims.

## Phase 3: PySpark & Delta Lake Medallion Lakehouse (`Bronze -> Silver -> Gold`)
- **Scope**:
  - **Bronze**: Ingest raw sales, products, stores, calendar, and price/promotion schedules into Delta tables with `_ingestion_ts`, `_source_file`, `_dataset_version`, and `_batch_id`.
  - **Silver**: Enforce schemas, normalize identifiers and dates, deduplicate (`(series_id, date)` deterministic tie-break), handle missing prices/values, run data quality assertions, and write rejected rows to an auditable Delta quarantine table (`silver_quarantine`).
  - **Gold**: Compute strictly origin-shifted lags (`1, 7, 14, 28`), shifted rolling means/stds (`7, 14, 28`), demand trend slopes, Syntetos-Boylan intermittency (`ADI`, `CV^2`), calendar/holiday/SNAP covariates, and known-at-origin promo flags.
- **Verification Gate**: Measure wall-clock processing time, row counts, and rows/sec throughput; pass idempotent re-ingestion and Delta schema evolution tests.

## Phase 4: Statistical Baselines, Global/Local ML Models, Chronological Backtesting & MLflow
- **Scope**:
  - Chronological split (`train` -> `validation` -> frozen SHA-256 hashed `test`), plus 3-origin rolling-origin backtesting across horizons `h in {1, 7, 14, 28}` (both rolling 1-step and fixed-origin direct multi-horizon without future sales leakage).
  - Statistical baselines: `SeasonalNaive7d`, `MovingAverage28d`, `ExponentialSmoothingETS`.
  - Global ML models: `HistGradientBoosting`, `XGBoost`, `LightGBM` (plus local per-series comparison on top-volume vs intermittent subset, and preservation of unsuccessful experiments including unconstrained underforecasting configs).
  - Metrics: `MAE`, `RMSE`, `WAPE`, `Signed Bias`, `MASE`, `RMSSE`, empirical prediction interval (`P10-P90`) coverage, segmented metrics (horizon, category, store, volume tier, promo vs non-promo, intermittent vs smooth), and moving-block bootstrap 95% CIs.
  - MLflow experiment tracking, champion/challenger comparison, quality gates (accuracy + directional bias guardrails), promotion history, and rollback.
- **Verification Gate**: MLflow runs logged to PostgreSQL-backed tracking server; frozen test hash verified; unsuccessful & bias-rejected models preserved in `results/`.

## Phase 5: Idempotent Batch Inference Worker & Stochastic Inventory Simulation
- **Scope**:
  - Batch inference engine & background worker executing queued jobs asynchronously, persisting `(product_id, store_id, forecast_origin, horizon_days, target_date, point_forecast, lower_ci, upper_ci, model_version, execution_ts)` with `UNIQUE (series_id, forecast_origin, target_date, model_version)` upsert idempotency and explicit separation of `model_inference_ms` vs `total_batch_ms`.
  - Discrete-event stochastic inventory simulator (`(R, s, S)` / reorder-point + safety-stock policy) comparing baseline vs ML forecasts under identical random seeds and demand scenarios, plus sensitivity analysis across lead times (`L in {2, 5, 9}` days), starting stock levels, and shortage-to-holding cost ratios.
- **Verification Gate**: Rerunning identical batch creates zero duplicates; partial-write failure test rolls back cleanly; inventory simulation outputs full cost/service metrics flagged as `SIMULATED`.

## Phase 6: FastAPI Backend, PostgreSQL Migrations, OpenTelemetry & RBAC Security
- **Scope**: Build FastAPI service with SQLAlchemy 2.0, Alembic migrations, OpenTelemetry tracing, structured RFC-7807-style error payloads, token-bucket rate limiting, RBAC (`viewer`, `analyst`, `model_reviewer`, `administrator`), startup fail-closed production validator, tamper-evident promotion/admin audit log, and all 16 required API endpoint domains.
- **Verification Gate**: Clean Alembic migration from empty Postgres DB; integration tests verify every endpoint and RBAC denial (`401`/`403`/`422`/`429`).

## Phase 7: Next.js 14 Retail Operations Dashboard
- **Scope**: Build TypeScript + Tailwind CSS web console covering all 14 views (Executive Overview, Product & Store Selector, Historical Sales, Forecasting Workbench, Actual vs Predicted, Forecast Accuracy, Forecast Bias, Promotion Analysis, Model Comparison, Inventory Simulation with prominent `SIMULATED` banner, Model Registry, Training Jobs, Data Quality, Monitoring & Alerts) with loading/empty/error states and live backend actions.
- **Verification Gate**: `npm ci`, `npm run typecheck`, and `npm run build` pass cleanly with committed `package-lock.json`.

## Phase 8: 15 Controlled Engineering Failure Experiments, Drift Monitoring & Test Suite
- **Scope**: Execute all 15 controlled failure experiments (leakage, duplicates, missing sales, schema drift, misaligned rolling window, future promo unavailability, systematic underforecasting, demand distribution shift, missing model artifact, interrupted batch, partial persistence rollback, unauthorized promotion, failed quality gate, DB connection outage, lead-time misconfiguration), implement feature/demand/performance drift detection (handling unarrived actuals), and run the full Pytest suite.
- **Verification Gate**: All 15 incidents verified via execution with before/after measurements in `results/failure_experiments_report.json` and `docs/FAILURE_EXPERIMENTS.md`; full Pytest suite passes 100%.

## Phase 9: Complete Docker Compose Verification & Live Screenshot Capture
- **Scope**: Boot full `compose.yaml` stack (`postgres`, `mlflow`, `backend`, `worker`, `frontend`), execute end-to-end data-to-dashboard pipeline, verify state persistence across `docker compose restart`, and capture live browser screenshots of key operational views into `docs/screenshots/`.
- **Verification Gate**: All services healthy; persisted forecasts and registry history survive container restart; screenshots verified and linked in `README.md` with exact live metrics.

## Phase 10: 7-Stage Technical Study Guide, FDE/Interview Prep, Skeptical Review, Sanitized ZIP & GitHub Repo
- **Scope**: Complete `docs/STUDY_GUIDE_7_STAGES.md`, `docs/PROJECT_INTAKE_AND_INTERVIEW_PREP.md` (40 technical Qs, 15 troubleshooting scenarios, 10 FDE scenarios), `docs/INDEPENDENT_ENGINEERING_REVIEW.md`, GitHub Actions CI + Azure Container Apps & Databricks IaC templates, sanitized ZIP packaging (excluding restricted M5 raw data and secrets), and public GitHub repository publication.
- **Verification Gate**: Skeptical checklist passes; ZIP inspected for zero leaked secrets or restricted data; GitHub repository live and verified.
