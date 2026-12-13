# System Requirements Specification (`docs/REQUIREMENTS.md`)

## 1. Business & Operational Scope
Enterprise Retail Demand Intelligence delivers daily SKU-store level demand forecasts, directional bias diagnostics, model lifecycle governance, and stochastic replenishment simulations for multi-store retail and front-of-store consumables operations.

---

## 2. Functional Requirements

### FR-01: Data Acquisition & Provenance
- **FR-01.1**: Support reproducible preparation of the public **M5 Forecasting - Accuracy** dataset (`>= 100,000` daily item-store observations; target `328,500` observations across `300` series × `1,095` days, 10 stores, 7 departments) without committing redistribution-restricted raw CSV/ZIP data.
- **FR-01.2**: Emit a SHA-256 dataset manifest verifying file integrity, row volumes, date boundaries, and redistribution rules.
- **FR-01.3**: Provide an open-licensed deterministic synthetic CI fixture (`10,080` observations) for automated CI pipelines.

### FR-02: Medallion Data Architecture (PySpark + Delta Lake)
- **FR-02.1 (Bronze)**: Ingest raw sales, products, stores, calendar, and price/promotion schedules into ACID Delta Lake tables preserving `_ingestion_ts`, `_source_file`, `_dataset_version`, and `_batch_id`.
- **FR-02.2 (Silver)**: Validate schemas, normalize dates/identifiers, deduplicate `(series_id, date)` keys deterministically, impute/flag missing prices, and route invalid records (negative sales, malformed dates, missing primary keys, corrupt prices) into an auditable `silver_quarantine` Delta table with explicit rejection reasons.
- **FR-02.3 (Gold)**: Materialize forecast-ready Delta feature tables with strictly shifted lags (`1, 7, 14, 28`), shifted rolling statistics (`7, 14, 28` mean/std), trend slope, calendar/holiday/SNAP covariates, known-at-origin promo flags, and Syntetos-Boylan intermittency classification (`ADI`, `CV^2`), supporting idempotent reruns and Delta schema evolution.

### FR-03: Statistical Baselines & Machine Learning Forecasters
- **FR-03.1**: Implement `SeasonalNaive7d`, `MovingAverage28d`, and `ExponentialSmoothingETS` baselines using identical historical cutoffs and horizons.
- **FR-03.2**: Implement global multi-series `HistGradientBoosting`, `XGBoost`, and `LightGBM` forecasters across horizons `h in {1, 7, 14, 28}` (supporting both rolling 1-step-ahead and fixed-origin direct multi-horizon forecasting without future actuals leakage), plus local per-series model comparison on a stratified benchmark subset.
- **FR-03.3**: Select champion configurations exclusively on chronological validation splits and evaluate once on a frozen, SHA-256 hashed untouched test population.
- **FR-03.4**: Preserve unsuccessful experiments (including models that improve WAPE while violating directional underforecasting bias limits).

### FR-04: Forecasting Metrics & Segmented Diagnostics
- **FR-04.1**: Compute `MAE`, `RMSE`, `WAPE`, `Signed Forecast Bias`, `MASE`, `RMSSE`, empirical prediction interval (`P10-P90`) coverage, training duration, batch inference latency, and Spark throughput.
- **FR-04.2**: Segment metrics by forecast horizon (`1, 7, 14, 28`), product category, store, demand volume tier, promotion status, and demand intermittency class (`smooth`, `erratic`, `intermittent`, `lumpy`), with moving-block bootstrap 95% confidence intervals.

### FR-05: MLflow Model Lifecycle, Quality Gates & Rollback
- **FR-05.1**: Track dataset version, feature hash, Git commit, package versions, hyperparameters, metrics, and model artifacts in MLflow.
- **FR-05.2**: Enforce automated promotion gates validating maximum WAPE, improvement over best statistical baseline, maximum absolute bias (`<= 8.0%`), minimum signed underforecasting floor (`>= -8.0%`), and Silver data completeness (`>= 98.0%`).
- **FR-05.3**: Block promotion of rejected models via API, maintain auditable promotion history in PostgreSQL, and support instant rollback to prior approved champion versions.

### FR-06: Idempotent Batch Inference & Stochastic Inventory Simulation
- **FR-06.1**: Run scheduled/manual batch forecasting asynchronously via a background worker, enforcing idempotent database persistence (`UNIQUE (series_id, forecast_origin, target_date, model_version)`), atomic rollback on partial write failure, and separate instrumentation of pure model runtime vs. end-to-end batch duration.
- **FR-06.2**: Simulate `(R, s, S)` periodic-review reorder-point + safety-stock inventory policies driven by baseline vs. ML forecasts under identical random seeds and demand scenarios, measuring stockout frequency, fill rate, cycle service level, average on-hand inventory, holding cost, shortage cost, total simulated cost, and lead-time/cost/starting-stock sensitivity grids.

### FR-07: Backend API, Frontend Console, Security & Monitoring
- **FR-07.1**: Expose typed FastAPI endpoints backed by PostgreSQL 16 + SQLAlchemy 2.0 + Alembic migrations + OpenTelemetry tracing across all 16 required operational domains.
- **FR-07.2**: Enforce RBAC (`viewer`, `analyst`, `model_reviewer`, `administrator`), fail-closed production startup config checks, rate limiting, and SHA-256 artifact integrity verification before model deserialization.
- **FR-07.3**: Deliver a 14-view Next.js 14 + TypeScript + Tailwind CSS retail operations console displaying explicit `SIMULATED` badges on inventory outputs and supporting interactive forecasting, comparison, registry governance, and simulation without editing code.
- **FR-07.4**: Monitor missing/duplicate rates, feature PSI/KS drift, demand distribution shift, realized forecast accuracy/bias (explicitly reporting `AWAITING_ACTUALS` when ground truth has not yet arrived), and reviewable retraining policy triggers.

---

## 3. Non-Functional Requirements
- **NFR-01 (Reproducibility)**: Deterministic random seeds (`42`), pinned `requirements.lock` and `package-lock.json`, frozen test split SHA-256 hash.
- **NFR-02 (Non-Blocking API)**: Training and batch inference requests enqueue jobs (`HTTP 202 Accepted`) processed by the worker service without blocking FastAPI request workers.
- **NFR-03 (Container Persistence)**: PostgreSQL state, MLflow runs/artifacts, and Delta Lake tables survive `docker compose restart`.
