# Enterprise Retail Demand Intelligence

> **Independent Engineering Implementation & Governance Disclaimer**: This repository is an independent classical machine learning, data engineering, MLOps, and stochastic inventory planning platform built on the public **M5 Forecasting - Accuracy** retail benchmark dataset (and an open-licensed MIT/CC0 deterministic CI fixture). Publicly documented retail and pharmacy supply chain problems serve strictly as industry context. Dataset measurements, model metrics, and **explicitly simulated** inventory outcomes are **never** represented as Walgreens employment achievements or live corporate cost reductions.

---

## 1. Platform Overview & Architecture

**Enterprise Retail Demand Intelligence** delivers reproducible SKU-store daily demand forecasts, directional bias quality gates, MLflow model lifecycle management, idempotent asynchronous batch inference, and stochastic `(R, s, S)` replenishment policy simulation across **328,500 real daily M5 retail observations** (`300` stratified SKU-store series × `1,095` days across all `10` stores in CA, TX, WI and all `7` departments).

```mermaid
flowchart LR
    subgraph DATA["1. Data & Medallion Lakehouse (Local PySpark 3.5 + Delta 3.2)"]
        M5["M5 Verified Archive (SHA-256: 0349ba38...)"] --> BRZ["Bronze Delta (5 Tables, 658,345 rows)"]
        BRZ --> SLV["Silver Delta (328,500 Validated Rows)"]
        BRZ --> QRN["Silver Quarantine Delta (Auditable Rejections)"]
        SLV --> GLD["Gold Delta Feature Store (320,100 rows x 35 Shifted Features)"]
    end

    subgraph ML["2. Backtesting, Baselines, GBDT & Bias Gates"]
        GLD --> SPL["3 Rolling Val Origins + Frozen Hashed Test (28d)"]
        SPL --> BAS["Baselines: SeasonalNaive7d, MA28d, Holt-Winters/SES ETS"]
        SPL --> MOD["Global & Local ML: HistGB, XGBoost, Tweedie LightGBM, L1 Challenger"]
        BAS --> QG["6-Check Quality & Signed Bias Gate ([-8%, +8%])"]
        MOD --> QG
        QG --> MLF["MLflow Tracking & Registry (:5000)"]
    end

    subgraph SERVE["3. Serving, Simulation, Monitoring & Console"]
        MLF <--> WRK["Async Worker (Idempotent ON CONFLICT Upsert)"]
        WRK --> PG[("PostgreSQL 16 + Alembic (:5432)")]
        PG <--> API["FastAPI + 4-Role RBAC + OTel (:8000)"]
        API <--> SIM["Stochastic (R, s, S) Inventory Simulator (SIMULATED)"]
        API <--> MON["Feature PSI/KS, Demand Shift & AWAITING_ACTUALS Monitor"]
        API <--> UI["Next.js 14-Tab Retail Operations Console (:3000)"]
    end
```

### Key Engineering & MLOps Guarantees
- **Observed Sales $\neq$ Unconstrained Demand**: Public M5 POS transactions lack historical shelf stockout flags (`60.26%` zero-sale days across `203` intermittent, `50` lumpy, `37` smooth, and `10` erratic series). Silver flags `57,370` extended ($\ge 21$-day) zero-sale streak days via `potential_stockout_or_delist_flag` without fabricating demand.
- **Zero Future Information Leakage**: Every Gold rolling statistic uses strictly shifted PySpark window frames (`rowsBetween(-W, -1)`), and fixed-origin 28-day forecasting freezes historical covariates at $t_0$ — verified mathematically by `test_future_target_mutation_invariance` (`max_feature_delta == 0.0` under `+50,000` future target perturbation).
- **Accuracy + Directional Bias Quality Gates**: Pointwise WAPE improvement alone cannot promote a model. Our non-bypassable promotion gate enforces `WAPE <= 0.65`, `>= 2.0%` relative WAPE gain over the best statistical baseline, `RMSSE < 1.0`, `|Signed Bias| <= 8.0%`, and `Signed Bias >= -8.0%` — automatically blocking systematic underforecasters (`LightGBM_L1_MedianBiased`) via `HTTP 409 MODEL_QUALITY_GATE_FAILED`.
- **Fail-Closed Security & Pre-Load Artifact Integrity**: Four-tier RBAC (`viewer`, `analyst`, `model_reviewer`, `administrator`), production startup refusal if `ENABLE_DEMO_AUTH=true`, path confinement to `ARTIFACTS_ROOT`, and cryptographic SHA-256 verification *before* model deserialization (`12/12` controls verified in [`results/security_verification.json`](results/security_verification.json)).

---

## 2. Live Retail Operations Console Walkthrough (Screenshots)

Captured directly from our clean 5-container Docker Compose deployment (`http://localhost:3000`, `328,500` M5 observations, `8,400` persisted PostgreSQL champion test forecasts, `7` live MLflow runs, `LightGBM_Global` Champion):

### 1) Executive Overview — Cohort KPIs (`328,500` Obs), Champion WAPE (`42.50%`), Bias (`-7.98%`) & Simulated Fill Rate (`82.36%`)
![Executive Overview](docs/screenshots/01_executive_overview.png)

### 2) Actual vs. Predicted Horizon Analysis (`FOODS_2_197_CA_1_evaluation`: `27.42%` SKU WAPE, `6.013` MAE, `P10–P90` Interval Ribbon)
![Actual vs Predicted Analysis](docs/screenshots/02_actual_vs_predicted.png)

### 3) Model Comparison — Statistical Baselines vs. Global & Local ML (`Frozen Test SHA-256` + 95% Block-Bootstrap CIs)
![Model Comparison](docs/screenshots/03_model_comparison.png)

### 4) Directional Signed Forecast Bias Diagnostics (`[-8%, +8%]` Gate Corridor Blocking `-13.69%` / `-18.24%` L1 Underforecaster)
![Forecast Bias Analysis](docs/screenshots/04_forecast_bias.png)

### 5) Interactive Stochastic `(R, s, S)` Inventory Policy Simulator (`SIMULATED OUTCOMES`: `75.40%` → `82.36%` Fill Rate + 27-Point Grid)
![Stochastic Inventory Simulation](docs/screenshots/05_inventory_simulation.png)

### 6) MLflow Model Lifecycle Registry, Non-Bypassable Quality Gates, SHA-256 Digests & Rollback Control
![Model Registry](docs/screenshots/06_model_registry.png)

### 7) Covariate Feature Drift (`Max PSI 0.0765`), Demand Shift (`PSI 0.0212`), Realized Accuracy & Retraining Governance (`Auto-Promote: false`)
![Monitoring and Drift](docs/screenshots/07_monitoring_and_drift.png)

---

## 3. Verified Empirical Engineering Results (Real M5 Cohort)

### 3.1 Dataset & Local PySpark 3.5.3 + Delta Lake 3.2.1 Medallion Throughput
*(Source: [`results/dataset_manifest.json`](results/dataset_manifest.json), [`results/medallion_metrics.json`](results/medallion_metrics.json) — executed locally on `SPARK_MASTER=local[4]`, never described as Azure Databricks)*

| Medallion Layer | Storage Format | Processed Rows | Wall-Clock Time | Measured Throughput | Key Verification Result |
|---|---|---:|---:|---:|---|
| **Raw M5 Archive** | Kaggle Official ZIP/CSVs | `59,181,090` raw obs | `53.75s` prep | — | SHA-256 `0349ba38a2efd30d0f5acc6394c1110e140e1a990c650d7b5ca44c5b25dd12f5` verified |
| **Bronze Ingestion** | 5 ACID Delta Tables | `658,345` total rows | `83.28s` | `7,905.3 rows/sec` | Sales (`328,500` @ `8,738.8 r/s`), Promos (`328,500` @ `26,386.0 r/s`), idempotent `MERGE` |
| **Silver Validation** | Clean + Quarantine Delta | `328,500` valid rows | `62.33s` | `5,270.2 rows/sec` | `100.0%` completeness, `0.0%` dupes, `791` (`0.24%`) missing prices imputed, `57,370` zero-streak days flagged |
| **Gold Feature Store** | ACID Delta + Parquet Snap | `320,100` × `35` cols | `65.52s` | `4,885.4 rows/sec` | `delta_version=1` (`MERGE`), `0.0` future-mutation leakage, schema evolution verified |

### 3.2 Forecasting Benchmark: Statistical Baselines vs. Machine Learning Models
Evaluated across **3 chronological rolling validation origins** (`2016-01-31`, `2016-02-28`, `2016-03-27`; `25,200` SKU-day predictions) and scored once on the **frozen untouched 28-day test window** (`2016-04-25` to `2016-05-22`, `8,400` SKU-day predictions, `37,729` realized units, frozen SHA-256 `64119502e409c1ed9dd7402ffb0e32c2a773137c107792cbfda45cd31a575659`):

| Model | Family / Lifecycle Role | Rolling Val WAPE (28d Fixed) | Rolling 1d-Ahead Val WAPE | Val Signed Bias | Frozen Test WAPE | Frozen Test MAE | Frozen Test RMSE | Frozen Test Signed Bias | Quality Gate Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`SeasonalNaive_7d`** | Statistical Baseline | `50.28%` | `48.89%` | `-3.34%` | `51.33%` | `2.305` | `5.809` | `-6.64%` | Baseline Ref |
| **`MovingAverage_28d`** | Statistical Baseline | `45.73%` | `42.46%` | `-1.10%` | `45.44%` | `2.041` | `5.424` | `-5.49%` | Best Val Baseline |
| **`ExponentialSmoothing_ETS`** | Statistical Baseline (HW7 + SES) | `46.79%` | — | `+4.52%` | `43.01%` | `1.932` | `4.978` | `-7.21%` | Baseline Ref |
| **`LightGBM_Global` (Tweedie `p=1.2`)** | **ML Global — `CHAMPION`** | **`43.97%`** | **`38.36%`** | **`-2.87%`** | **`42.50%`** | **`1.909`** | **`5.029`** | **`-7.98%`** | **PASSED ALL 6 GATES** |
| **`HistGradientBoosting_Global`** | ML Global — `APPROVED_CHALLENGER` | `43.99%` | `39.14%` | `-0.36%` | `42.42%` | `1.905` | `4.892` | `-6.25%` | **PASSED ALL 6 GATES** |
| **`XGBoost_Global`** | ML Global — `REJECTED_CHALLENGER` | `45.47%` | `39.47%` | `+1.30%` | `42.67%` | `1.917` | `4.916` | `-7.51%` | Rejected (`<2%` Val Gain) |
| **`LightGBM_L1_MedianBiased`** | ML Global — `REJECTED_CHALLENGER` | `41.67%` | `35.85%` | **`-13.69%`** | `41.14%` | `1.848` | `5.093` | **`-16.82%`** | **REJECTED (Bias Gate!)** |

> **Why `LightGBM_L1_MedianBiased` Was Rejected (Empirical Proof of Section 15)**: Minimizing pointwise L1 (`mae`) loss on zero-heavy retail demand (`60.26%` zeros) estimates the conditional median rather than the conditional mean — underforecasting total volume by **`-13.69%` on validation** and **`-16.82%` on test**. Promoting it would starve store replenishment.

### 3.3 Stochastic `(R, s, S)` Inventory Simulation Results (`SIMULATED OUTCOMES ONLY`)
*(Source: [`results/inventory_simulation_results.json`](results/inventory_simulation_results.json) — synthetic assumptions: `L = 5d` lead time, `R = 7d` review cadence, `7.0d` starting supply, target `z = 1.645`, `\$0.12/u/day` holding cost, `\$2.16/u` shortage penalty, `\$12.00` order cost, `5` Monte Carlo scenarios, identical `random_seed = 42` across `300` series × `28` days. **Never claim as real retailer cost reductions.**)*

| Simulated Replenishment Policy | Fill Rate | Cycle Service Level | Stockout Frequency | Lost Sales (Units) | Holding Cost (Sim) | Shortage Cost (Sim) | Total Simulated Cost |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Baseline (`SeasonalNaive_7d`) Policy** | `75.40%` | `70.35%` | `11.57%` | `9,295.0` | `\$19,123.85` | `\$20,077.20` | `\$45,037.85` |
| **Champion ML (`LightGBM_Global`) Policy** | **`82.36%`** | **`81.58%`** | **`7.01%`** | **`6,664.2`** | `\$22,141.25` | `\$14,394.67` | **`\$43,097.52`** |
| **Rejected Biased L1 (`LightGBM_L1`) Policy** | `71.65%` | `57.55%` | **`16.17%`** | `10,710.0` | `\$16,023.29` | `\$23,133.60` | `\$44,878.49` |

---

## 4. Reproducible Local Deployment & Verification Quick Start

### Hardware Requirements & Measured Startup Times
- **Minimum Hardware**: 4 CPU cores, 8 GB RAM available to Docker Engine (`SPARK_DRIVER_MEMORY=2g..3g`), 6 GB free disk.
- **Measured Container Startup**: `postgres` (`~4s`), `mlflow` (`~8s`), `backend` + clean Alembic migrations (`~10s`), `worker` (`~5s`), `frontend` (`~6s`) — full 5-service stack ready in `~25–35s`.

### 1) Configure Environment & Launch 5-Service Docker Compose Stack
```bash
cp .env.example .env
docker compose up -d postgres mlflow backend worker frontend

# Verify Liveness, Database Readiness & MLflow Server
curl -fsS http://127.0.0.1:8000/health/live
curl -fsS http://127.0.0.1:8000/health/ready
curl -fsS http://127.0.0.1:5000/health
```

### 2) Acquire M5 Data (or Use Bundled Open CI Fixture) & Run Complete Pipeline
Raw M5 files are redistribution-restricted under Kaggle rules and excluded from Git; see [`data/README.md`](data/README.md) to place `m5-forecasting-accuracy.zip` under `data/raw/m5/extracted/`, or run immediately out-of-the-box with `--dataset-mode ci_fixture`:
```bash
# Option A: Fast deterministic open-licensed CI fixture (zero external credentials required)
docker compose exec -T backend python scripts/run_full_pipeline.py --dataset-mode ci_fixture --fast-mode

# Option B: Full verified 328,500-observation M5 cohort (when data/raw/m5/extracted/ is present)
docker compose exec -T backend python scripts/run_full_pipeline.py --dataset-mode m5_local
```

### 3) Run Linting, Static Typing, PySpark/Delta/MLflow Integration Tests & Security Audit
```bash
docker compose exec -T backend sh -c \
  "ruff check backend pipelines features forecasting models workers inventory_simulation evaluation scripts tests && \
   mypy --cache-dir=/tmp/mypy backend pipelines features forecasting models workers inventory_simulation evaluation && \
   pytest -v && \
   python scripts/run_security_verification.py"

cd frontend && npm ci && npm run typecheck && npm run build
```

### 4) Access Operational Interfaces
- **Retail Demand Operations Console (14 Tabs)**: `http://localhost:3000`
- **FastAPI OpenAPI Documentation**: `http://localhost:8000/docs`
- **MLflow Experiment & Registry UI**: `http://localhost:5000`

---

## 5. Engineering Governance & Documentation Index

- [`AGENTS.md`](AGENTS.md) — Operating charter, anti-leakage rules, non-misrepresentation policy
- [`PLANS.md`](PLANS.md) & [`PROJECT_STATE.md`](PROJECT_STATE.md) — 10-phase verification plan & live execution status matrix
- [`docs/REQUIREMENTS.md`](docs/REQUIREMENTS.md) & [`docs/ACCEPTANCE_CRITERIA.md`](docs/ACCEPTANCE_CRITERIA.md) — Functional/non-functional specs & AC matrix
- [`docs/DATA_GOVERNANCE.md`](docs/DATA_GOVERNANCE.md) — Observed sales vs. demand censoring, M5 licensing, Silver quarantine contract
- [`docs/THREAT_MODEL.md`](docs/THREAT_MODEL.md) — STRIDE analysis, RBAC matrix, fail-closed startup, SHA-256 artifact integrity
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — Local execution vs. proposed Azure Container Apps & Databricks specs
- [`docs/FAILURE_EXPERIMENTS.md`](docs/FAILURE_EXPERIMENTS.md) — All **15 controlled failure experiments** with measured before/after outputs
- [`docs/STUDY_GUIDE_7_STAGES.md`](docs/STUDY_GUIDE_7_STAGES.md) — Complete **7-stage beginner-to-advanced technical study guide**
- [`docs/PROJECT_INTAKE_AND_INTERVIEW_PREP.md`](docs/PROJECT_INTAKE_AND_INTERVIEW_PREP.md) — Intake dossier, 5 resume bullets, 40 interview Q&As, 15 troubleshooting & 10 FDE scenarios
- [`docs/INDEPENDENT_ENGINEERING_REVIEW.md`](docs/INDEPENDENT_ENGINEERING_REVIEW.md) — 12-dimension skeptical audit, unsuccessful experiments & residual limitations
