# PROJECT_STATE.md — Live Implementation & Verification Ledger

> **Status Legend**:
> - `EXECUTED & VERIFIED`: Code written, executed against real local runtime/data, outputs recorded in `results/`.
> - `IN PROGRESS`: Currently undergoing final container deployment & screenshot verification.
> - `PROPOSED INFRASTRUCTURE (NOT PROVISIONED)`: Cloud deployment specifications (Azure Container Apps, Azure Databricks) authored and validated syntactically, not provisioned in paid cloud accounts.
> - `DOCUMENTED CONSTRAINT / LIMITATION`: Inherent dataset or single-node environment boundary disclosed transparently.

## Current Phase
- **Active Phase**: Phase 10 — All 10 Phases Complete & Verified End-to-End
- **Last Updated (UTC)**: 2026-12-14

## Component Status Matrix

| Component | Classification | Runtime / Evidence Path | Verified Measurement / Notes |
|---|---|---|---|
| Raw M5 Dataset Archive Verification | `EXECUTED & VERIFIED` | `data/manifest/dataset_manifest.json` | `m5-forecasting-accuracy.zip` SHA-256 `0349ba38...` (`48,009,163` bytes; `59,181,090` raw obs) |
| Stratified 300-Series M5 Cohort (`328,500` obs) | `EXECUTED & VERIFIED` | `results/dataset_manifest.json` | `300` series × `1,095` days (`2013-05-24..2016-05-22`), `10` stores, `240` products, `1,378,637` units |
| Deterministic Open-Licensed CI Fixture (`10,080` obs) | `EXECUTED & VERIFIED` | `data/fixtures/ci_retail/fixture_manifest.json` | `24` series × `420` days (MIT/CC0) for fast GitHub Actions CI |
| Engineering Governance & Threat Model Docs | `EXECUTED & VERIFIED` | `AGENTS.md`, `PLANS.md`, `docs/*.md` | Full specification, STRIDE threat model, 7-stage study guide, FDE/interview dossier |
| PySpark 3.5.3 + Delta Lake 3.2.1 Medallion (`Bronze/Silver/Gold`) | `EXECUTED & VERIFIED` | `results/medallion_metrics.json`, `results/data_quality_report.json` | Bronze `658,345` rows (`7,905 r/s`), Silver `328,500` rows (`5,270 r/s`, `100%` completeness), Gold `320,100` × `35` features (`4,885 r/s`) |
| Statistical Baselines (`SeasonalNaive`, `MA28`, `ETS`) | `EXECUTED & VERIFIED` | `results/model_comparison.json` | Identical frozen test (`8,400` rows): `SeasonalNaive_7d` WAPE `51.33%`, `MA28d` `45.44%`, `ETS` `43.01%` |
| Global & Local ML Forecasters (`HistGB`, `XGBoost`, `LightGBM`) | `EXECUTED & VERIFIED` | `results/model_comparison.json`, `results/segmented_metrics.json` | `LightGBM_Global` Champion: Val WAPE `43.97%` (Bias `-2.87%`), Frozen Test WAPE `42.50%` (MAE `1.909`, RMSSE `0.858`) |
| Directional Bias Gate & Preserved Unsuccessful Models | `EXECUTED & VERIFIED` | `results/unsuccessful_experiments.json` | `LightGBM_L1_MedianBiased` (`-13.69%` val bias, `-16.82%` test bias) automatically REJECTED by quality gate |
| MLflow Experiment Tracking & Registry Rollback | `EXECUTED & VERIFIED` | `models/registry.py`, `backend/app/services/lifecycle_service.py` | Tracks dataset/test SHA-256, feature hash, Git SHA, dependencies, gates & rollback history |
| Idempotent Async Batch Inference Worker | `EXECUTED & VERIFIED` | `workers/batch_inference.py`, `workers/job_runner.py` | Atomic `uq_forecast_idempotent` upsert; `159.1 ms` model exec vs `1,624.8 ms` total batch in `EXP-10` |
| Stochastic Inventory Policy Simulator (`(R, s, S)`) | `EXECUTED & VERIFIED` | `results/inventory_simulation_results.json` | **SIMULATED** (`seed=42`): Fill rate `75.40%` (Baseline) $\rightarrow$ `82.36%` (Champion ML) vs `71.65%` (Biased L1); 27-point sensitivity grid |
| 15 Controlled Failure Experiments & Drift Monitor | `EXECUTED & VERIFIED` | `results/failure_experiments_report.json`, `docs/FAILURE_EXPERIMENTS.md` | `15 / 15` incidents verified via code execution (`152.26s`) |
| 12-Control Security, RBAC & SHA-256 Artifact Checks | `EXECUTED & VERIFIED` | `results/security_verification.json` | `12 / 12` controls passed (`401`, `403`, `409`, `422`, `429`, fail-closed prod guard, SHA-256 pre-load check) |
| Next.js TypeScript Retail Operations Console (14 Tabs) | `EXECUTED & VERIFIED` | `frontend/`, `frontend/package-lock.json` | `tsc --noEmit` & `next build` verified (`0` errors, `121 kB` First Load JS) |
| Full Docker Compose Stack & Restart Persistence | `EXECUTED & VERIFIED` | `compose.yaml`, `docs/screenshots/*.png` | All 5 containers healthy; `7` models, `8,400` forecasts & `7` MLflow runs verified across `docker compose restart`; 7 UI screenshots captured |
| GitHub Actions CI (`ci.yml`, `full-evaluation.yml`) | `IMPLEMENTED (WORKFLOW CONFIG)` | `.github/workflows/` | Deterministic CI fixture gate + separate authorized Kaggle M5 workflow |
| Azure Container Apps & Azure Databricks IaC | `PROPOSED INFRASTRUCTURE (NOT PROVISIONED)` | `infra/azure/container-apps.bicep`, `infra/databricks/medallion_job.json` | No paid cloud resources provisioned without authorization |
| Unconstrained Customer Demand Observation | `DOCUMENTED CONSTRAINT / LIMITATION` | `docs/DATA_GOVERNANCE.md` | M5 omits historical shelf inventory/stockout flags; `57,370` >=21d zero-streak days flagged diagnostically |
