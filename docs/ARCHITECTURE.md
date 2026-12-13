# System Architecture (`docs/ARCHITECTURE.md`)

## 1. End-to-End Platform Architecture

```mermaid
flowchart TB
    subgraph SRC["1. Data Acquisition & Governance"]
        M5["M5 Forecasting Archive (SHA-256 Verified)"]
        FIX["Deterministic Open CI Fixture (10,080 obs)"]
        MAN["Dataset Manifest (SHA-256 + Volume Audit)"]
        M5 --> MAN
        FIX --> MAN
    end

    subgraph LAKE["2. Local PySpark 3.5 + Delta Lake 3.2 Medallion"]
        BRZ["Bronze Delta Tables (Sales, Products, Stores, Calendar, Promos)"]
        SLV["Silver Delta Tables (Validated, Deduped, Normalized)"]
        QRN["Silver Quarantine Delta Table (Auditable Rejections)"]
        GLD["Gold Delta Feature Store (Origin-Shifted Lags, Rolling Stats, ADI/CV2)"]
        MAN --> BRZ
        BRZ --> SLV
        BRZ --> QRN
        SLV --> GLD
    end

    subgraph ML["3. Forecasting, Backtesting & MLOps"]
        SPL["Chronological Train / Val / Frozen Hashed Test + Rolling Origins"]
        BAS["Statistical Baselines (SeasonalNaive7d, MA28d, ETS)"]
        GBDT["Global & Local ML (HistGB, XGBoost, LightGBM; h=1,7,14,28)"]
        GATE["Quality Gates (WAPE + Baseline Gain + Signed Bias >= -8%)"]
        MLF["MLflow Tracking & Model Registry (:5000)"]
        GLD --> SPL
        SPL --> BAS
        SPL --> GBDT
        BAS --> GATE
        GBDT --> GATE
        GATE --> MLF
    end

    subgraph APP["4. Serving, Simulation & Operations Console"]
        WRK["Async Training & Idempotent Batch Worker"]
        INV["Stochastic (R, s, S) Inventory Policy Simulator"]
        PG[("PostgreSQL 16 Operational DB (:5432)")]
        API["FastAPI + SQLAlchemy + Alembic + RBAC + OTel (:8000)"]
        MON["Feature PSI/KS, Demand Shift & Realized Error Monitor"]
        UI["Next.js 14 + TypeScript + Tailwind Retail Console (:3000)"]
        MLF <--> WRK
        GLD --> WRK
        WRK --> PG
        INV --> PG
        MON --> PG
        PG <--> API
        API <--> WRK
        API <--> INV
        UI <--> API
    end
```

---

## 2. Execution Reality vs. Cloud Infrastructure Targets

| Layer | Local Verified Execution (`compose.yaml`) | Cloud Target Specification (`infra/`) |
|---|---|---|
| **Lakehouse Compute** | Local PySpark `3.5.3` (`local[4]`) + Delta Lake `3.2.1` ACID tables on mounted volume (`data/lakehouse/`) | Azure Databricks Job Workflow (`infra/databricks/medallion_job.json`) writing to ADLS Gen2 Unity Catalog Delta tables *(Proposed, Not Provisioned)* |
| **Experiment & Registry** | Containerized `mlflow server` (`2.17.2`) backed by PostgreSQL 16 + `/mlflow/artifacts` volume | Azure Machine Learning / Databricks Managed MLflow Registry *(Proposed, Not Provisioned)* |
| **API & Async Worker** | Containerized `FastAPI` (`backend`) + dedicated `worker` container polling PostgreSQL `background_jobs` with `FOR UPDATE SKIP LOCKED` | Azure Container Apps (`infra/azure/container-apps.bicep`) with KEDA job scaling + Key Vault secrets *(Proposed, Not Provisioned)* |
| **Operational Store** | PostgreSQL `16` with Alembic schema migrations | Azure Database for PostgreSQL Flexible Server *(Proposed, Not Provisioned)* |
| **Observability** | OpenTelemetry SDK (`TracerProvider` + FastAPI & SQLAlchemy spans) + `/api/v1/system/metrics` & `/api/v1/monitoring/summary` | Azure Monitor / Application Insights OTLP Exporter *(Proposed, Not Provisioned)* |
| **Frontend Console** | Next.js `14` production build (`npm run build` + `npm run start`) on `:3000` | Azure Container Apps ingress / Azure Static Web Apps *(Proposed, Not Provisioned)* |

---

## 3. Relational Operational Schema (PostgreSQL 16)
Managed via Alembic (`backend/alembic/`):
1. `dataset_runs`: Tracks ingested dataset versions, SHA-256 manifest digest, Bronze/Silver/Gold/Quarantine row counts, throughput (`rows/sec`), and data completeness ratio.
2. `data_quality_reports`: Persists Silver validation metrics, duplicate rates, missing value rates, and quarantine reason breakdowns.
3. `background_jobs`: Asynchronous job queue (`INGESTION`, `FEATURE_GENERATION`, `TRAINING`, `BATCH_INFERENCE`, `INVENTORY_SIMULATION`) with status (`QUEUED`, `RUNNING`, `COMPLETED`, `FAILED`), payload JSON, timings, and structured error details.
4. `model_versions`: Registered baseline and ML candidate models linked to `mlflow_run_id`, `artifact_uri`, `artifact_sha256`, `dataset_version`, `feature_set_hash`, `git_commit`, hyperparameters, aggregate & segmented metrics, `quality_gate_passed`, `quality_gate_details`, and lifecycle stage (`CANDIDATE`, `CHAMPION`, `ARCHIVED`, `REJECTED`).
5. `model_promotions`: Immutable history of promotions, rejections, and rollbacks (`previous_model_version_id`, `new_model_version_id`, `action`, `actor`, `actor_role`, `reason`, `gate_snapshot`, `created_at`).
6. `forecast_predictions`: Idempotent batch forecast store (`UNIQUE (series_id, forecast_origin, target_date, model_version_id)`) recording `item_id`, `store_id`, `cat_id`, `forecast_origin`, `horizon_days`, `target_date`, `point_forecast`, `lower_p10`, `upper_p90`, `actual_sales` (nullable until realized), `model_version_id`, `batch_job_id`, and `created_at`.
7. `inventory_simulation_runs`: Persists synthetic simulation assumptions (`lead_time_days`, `review_period_days`, `service_level_target`, `unit_holding_cost`, `unit_shortage_cost`, `fixed_order_cost`, `starting_inventory_days`, `random_seed`), baseline vs. ML policy KPIs, sensitivity analysis table, and `is_simulated = TRUE`.
8. `monitoring_snapshots`: Stores missing/duplicate checks, feature PSI/KS drift scores, demand mean/zero-rate shift, realized forecast WAPE/bias (or `AWAITING_ACTUALS`), model age, and retraining policy recommendation.
9. `audit_events`: Auditable security and administrative event trail across RBAC actions.
