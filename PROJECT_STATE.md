# PROJECT_STATE.md — Live Implementation & Verification Ledger

> **Status Legend**:
> - `EXECUTED & VERIFIED`: Code written, executed against real local runtime/data, outputs recorded in `results/`.
> - `IMPLEMENTED (PENDING FULL RUN)`: Code written, awaiting end-to-end container verification.
> - `PROPOSED INFRASTRUCTURE (NOT PROVISIONED)`: Cloud deployment specifications (Azure Container Apps, Azure Databricks) authored and validated syntactically, not provisioned in paid cloud accounts.
> - `DOCUMENTED CONSTRAINT / LIMITATION`: Inherent dataset or single-node environment boundary disclosed transparently.

## Current Phase
- **Active Phase**: Phase 1 & Phase 2 -> Transitioning to Phase 3 (PySpark & Delta Lake Medallion Lakehouse)
- **Last Updated (UTC)**: 2026-12-13

## Component Status Matrix

| Component | Classification | Runtime / Evidence Path | Notes |
|---|---|---|---|
| Raw M5 Dataset Archive Verification | `EXECUTED & VERIFIED` | `data/manifest/dataset_manifest.json` | `m5-forecasting-accuracy.zip` SHA-256 `0349ba38...` (`48,009,163` bytes; `59,181,090` raw obs) |
| Stratified 300-Series M5 Cohort (`328,500` obs) | `IMPLEMENTED (PENDING FULL RUN)` | `scripts/prepare_m5_dataset.py` | 10 stores × 7 depts × 1,095 days (`d_847..d_1941`) |
| Deterministic Open-Licensed CI Fixture (`10,080` obs) | `IMPLEMENTED (PENDING FULL RUN)` | `scripts/generate_ci_fixture.py` | 24 series × 420 days for fast GitHub Actions CI |
| Engineering Governance & Threat Model Docs | `IN PROGRESS` | `AGENTS.md`, `PLANS.md`, `docs/*.md` | Full specification & security boundaries |
| PySpark 3.5.3 + Delta Lake 3.2.1 Medallion (`Bronze/Silver/Gold`) | `PENDING` | `pipelines/`, `features/` | Local Spark `local[4]` with bundled Delta ACID JARs |
| Statistical Baselines (`SeasonalNaive`, `MA28`, `ETS`) | `PENDING` | `models/baselines.py` | Identical forecast origins & horizons `h=1,7,14,28` |
| Global & Local ML Forecasters (`HistGB`, `XGBoost`, `LightGBM`) | `PENDING` | `models/ml_models.py`, `forecasting/` | Fixed-origin direct + rolling backtesting |
| MLflow Experiment Tracking & Quality Gate Registry | `PENDING` | `models/registry.py` | Accuracy + Signed Bias guardrails + Rollback |
| Idempotent Async Batch Inference Worker | `PENDING` | `workers/job_runner.py` | Upsert uniqueness + separated model vs batch latency |
| Stochastic Inventory Policy Simulator (`(R, s, S)`) | `PENDING` | `inventory_simulation/` | Explicit synthetic assumptions + lead-time/cost sensitivity |
| FastAPI + PostgreSQL 16 + Alembic + RBAC + OpenTelemetry | `PENDING` | `backend/` | 4 roles, fail-closed prod auth, 16 API domains |
| Next.js 14 TypeScript Operations Console (14 Tabs) | `PENDING` | `frontend/` | Live interactive forecasting, bias, simulation & registry UI |
| 15 Controlled Failure Experiments & Drift Engine | `PENDING` | `scripts/run_failure_experiments.py`, `evaluation/drift.py` | Executed root-cause & regression test matrix |
| Docker Compose Stack & Restart Persistence | `PENDING` | `compose.yaml`, `Dockerfile` | `postgres`, `mlflow`, `backend`, `worker`, `frontend` |
| Azure Container Apps & Azure Databricks IaC | `PROPOSED INFRASTRUCTURE (NOT PROVISIONED)` | `infra/azure/`, `infra/databricks/` | No paid cloud resources provisioned without authorization |
| Unconstrained Customer Demand Observation | `DOCUMENTED CONSTRAINT / LIMITATION` | `docs/DATA_GOVERNANCE.md` | M5 lacks historical on-hand stock/stockout flags |
