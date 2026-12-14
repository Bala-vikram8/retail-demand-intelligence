# Complete Seven-Stage Technical Study Guide (`docs/STUDY_GUIDE_7_STAGES.md`)

This study guide explains every domain, data engineering, machine learning, evaluation, MLOps, and operational concept implemented in **Enterprise Retail Demand Intelligence**, progressing from **Foundational (Beginner)** to **Principal / Production Architecture (Advanced)** depth.

---

## Stage 1: Retail Business Problem

### 1.1 Beginner Foundation — Why Retail Forecasting Matters
Every physical retail or front-of-store consumables location faces a daily balancing act for thousands of Stock Keeping Units (SKUs):
- **Order too little (Underforecasting)** $\rightarrow$ Empty shelves (**stockouts**), lost customer revenue, emergency expedited freight, and eroded shopper trust (especially acute for essential household and health consumables).
- **Order too much (Overforecasting)** $\rightarrow$ Excess working capital tied up on shelves and backrooms, storage congestion, markdowns, and expiration/spoilage write-offs.

### 1.2 Intermediate — Demand Drivers & Data Censoring
Real retail time series are governed by interacting structural forces:
1. **Multi-Scale Seasonality**: Intra-week shopping cycles (weekend surges), monthly paycheck and state SNAP benefit disbursement schedules (`snap_CA`, `snap_TX`, `snap_WI`), and annual holiday/weather cycles.
2. **Promotional & Price Elasticity**: Temporary markdowns (`>= 5%` below reference price) create demand spikes followed by post-promotion pantry-loading dips.
3. **Demand Censoring (`Observed Sales != Actual Customer Demand`)**: Point-of-sale (POS) registers record **completed transactions**, not customer purchase intent:
   $$Y_{\text{observed}, t} = \min\big(D_{\text{true}, t},\; I_{\text{available}, t}\big)$$
   When an item stocks out at 2:00 PM ($I_{\text{available}, t} = 0$), afternoon customer arrivals go unrecorded. Because the public **M5 Forecasting** dataset lacks historical on-hand inventory and stockout flags, true unconstrained demand cannot be established from observed sales alone. Our Silver pipeline flags extended `>= 21`-day zero-sale runs on active SKUs via `potential_stockout_or_delist_flag` rather than fabricating synthetic demand.

### 1.3 Advanced — Syntetos-Boylan Demand Intermittency Taxonomy
Retail catalogs follow a heavy-tailed Pareto distribution. Using **Average Inter-Demand Interval ($\text{ADI}$)** (mean days between positive sales) and **Squared Coefficient of Variation of non-zero demand sizes ($\text{CV}^2$)**:
- **Smooth ($\text{ADI} < 1.32,\; \text{CV}^2 < 0.49$)**: High-velocity staples; amenable to seasonal ETS and L2/Tweedie gradient boosting.
- **Erratic ($\text{ADI} < 1.32,\; \text{CV}^2 \ge 0.49$)**: Regular frequency but volatile basket sizes (bulk packs, promo-driven items).
- **Intermittent ($\text{ADI} \ge 1.32,\; \text{CV}^2 < 0.49$)**: Frequent zero-sale days with consistent unit purchases (`1` or `2` units when bought).
- **Lumpy ($\text{ADI} \ge 1.32,\; \text{CV}^2 \ge 0.49$)**: Frequent zeros combined with bursty multi-unit purchases — the hardest retail forecasting regime, where pointwise L1/median regression collapses toward zero and induces severe negative bias.

---

## Stage 2: Customer Discovery & Operational Workflows

### 2.1 Operational Personas
| Persona | Role in Platform (`RBAC`) | Decisions Supported | Failure Mode They Fear Most |
|---|---|---|---|
| **Store / Category Replenishment Planner** | `viewer` / `analyst` | Weekly `(R, s, S)` store order review across 10 stores & 3 categories | Systematic underforecasting causing shelf stockouts during peak/SNAP weeks |
| **Demand Forecasting Data Scientist** | `analyst` | Feature ablation, horizon degradation analysis (`h=1..28`), promo lift diagnostics | Subtle future data leakage inflating offline validation accuracy |
| **Model Risk & Governance Reviewer** | `model_reviewer` | Approving challenger promotion or executing emergency champion rollback | Uncontrolled promotion of a model that improves aggregate MAE while breaking store-level bias |
| **Platform / Data / MLOps Administrator** | `administrator` | Medallion ingestion, schema evolution, worker scaling, security audit | Partial batch writes, duplicate predictions, or unverified model binary execution |

### 2.2 Why Legacy Workflows Break
Legacy retail planning often relies on trailing 4-week moving averages (`MovingAverage_28d`) or manual spreadsheet overrides:
- Trailing averages lag behind weekly day-of-week peaks and calendar holidays.
- Conversely, naive ML proofs-of-concept often optimize pointwise MAE/MAPE without directional bias gates — reproducing the exact pathology documented in **Section 15**, where an earlier synthetic experiment cut WAPE from `25.04%` to `14.95%` while worsening signed bias from `-3.41%` to `-11.11%`.

---

## Stage 3: Solution Architecture, Lineage & Contracts

### 3.1 End-to-End Medallion-to-Serving Lineage

```mermaid
flowchart LR
    subgraph RAW["Raw Acquisition"]
        M5["M5 Raw Archive (SHA-256 Manifest)"]
        FIX["MIT/CC0 CI Fixture (10,080 rows)"]
    end

    subgraph MED["Local PySpark 3.5 + Delta Lake 3.2"]
        B["Bronze Delta (5 Raw Tables + Provenance)"]
        S["Silver Delta (Clean Retail Panel)"]
        Q["Silver Quarantine Delta (Rejected/Dups)"]
        G["Gold Delta Feature Store (29 Shifted Features)"]
        M5 --> B
        FIX --> B
        B --> S
        B --> Q
        S --> G
    end

    subgraph TRAIN["Evaluation & MLflow Lifecycle"]
        BT["3-Origin Rolling Val + Frozen Hashed Test"]
        MOD["Baselines (SNaive, MA28, ETS) + ML (HistGB, XGB, LGBM)"]
        QG["5-Rule Quality & Directional Bias Gate"]
        REG["MLflow (:5000) + PostgreSQL Registry (:5432)"]
        G --> BT --> MOD --> QG --> REG
    end

    subgraph OPS["Serving, Simulation & Monitoring"]
        WRK["Async Batch Worker (Idempotent Upsert)"]
        SIM["Stochastic (R, s, S) Inventory Simulator"]
        DRF["PSI/KS Feature, Demand & Realized Error Monitor"]
        UI["Next.js 14 Operations Console (:3000)"]
        REG --> WRK --> UI
        WRK --> SIM --> UI
        WRK --> DRF --> UI
    end
```

### 3.2 Model Lifecycle State Machine

```mermaid
stateDiagram-v2
    [*] --> BASELINE: Statistical Reference (SNaive / MA28 / ETS)
    [*] --> CANDIDATE: ML Run Passes All 5 Quality & Bias Gates
    [*] --> REJECTED: Fails WAPE, Baseline Gain, MASE, or Signed Bias Gate
    CANDIDATE --> CHAMPION: Authorized Promotion (model_reviewer / administrator)
    CHAMPION --> ARCHIVED: Superseded by New Champion or Rolled Back
    ARCHIVED --> CHAMPION: Instant Rollback Restores Prior Approved Version
    REJECTED --> REJECTED: API Promotion Blocked (HTTP 409 + Audit Log)
```

### 3.3 Operational Database Entity-Relationship Schema (PostgreSQL 16)

```mermaid
erDiagram
    DATASET_RUNS ||--o{ DATA_QUALITY_REPORTS : "dataset_version"
    MODEL_VERSIONS ||--o{ FORECAST_PREDICTIONS : "model_version_id"
    MODEL_VERSIONS ||--o{ MODEL_PROMOTIONS : "new_model_version_id"
    MODEL_VERSIONS ||--o{ INVENTORY_SIMULATION_RUNS : "model_version_id"
    MODEL_VERSIONS ||--o{ MONITORING_SNAPSHOTS : "active_model_version_id"
    BACKGROUND_JOBS ||--o{ FORECAST_PREDICTIONS : "batch_job_id"
    AUDIT_EVENTS {
        string id PK
        string actor
        string actor_role
        string action
        string outcome
        datetime created_at
    }
```

### 3.4 FastAPI Endpoint Reference Summary
| Method & Path | Min Role | Purpose |
|---|---|---|
| `GET /health/live`, `GET /health/ready` | Public | Liveness & DB connectivity readiness (`HTTP 503` on DB outage) |
| `POST /api/v1/auth/token`, `GET /api/v1/auth/me` | Public / `viewer` | Dev/test JWT issuance (disabled in prod) & RBAC principal inspection |
| `GET /api/v1/executive/overview` | `viewer` | Executive KPIs across dataset, champion accuracy/bias, simulation & drift |
| `GET /api/v1/catalog/series`, `/historical-sales` | `viewer` | Store/category/SKU catalog & trailing observed sales + promo timeline |
| `POST /api/v1/datasets/ingest` | `administrator` | Async `HTTP 202` PySpark + Delta Medallion ingestion job |
| `GET /api/v1/data-quality/report` | `viewer` | Silver validation completeness, duplicates, quarantine & SHA-256 manifest |
| `POST /api/v1/features/generate` | `administrator` | Async `HTTP 202` Gold Delta feature generation (with optional schema evolution) |
| `POST /api/v1/training/jobs`, `GET /training/jobs` | `administrator` / `viewer` | Non-blocking model training & rolling backtest queue + job status polling |
| `GET /api/v1/models/comparison` | `viewer` | Baselines vs ML, rolling 1d vs fixed-origin 28d, bootstrap CIs & segments |
| `GET /api/v1/experiments/history` | `viewer` | MLflow runs, dependencies, Git SHA & preserved unsuccessful experiments |
| `POST /api/v1/forecasts/generate`, `GET /forecasts` | `analyst` / `viewer` | Idempotent async batch inference & SKU-store forecast retrieval |
| `POST /api/v1/inventory/simulate`, `GET /simulations/latest` | `analyst` / `viewer` | Stochastic `(R, s, S)` inventory simulation (`is_simulated: true`) |
| `GET /api/v1/models/registry`, `POST /promote`, `POST /rollback` | `viewer` / `model_reviewer` | Registry table, gate-guarded promotion (`409` on failure) & instant rollback |
| `GET /api/v1/monitoring/summary`, `POST /evaluate` | `viewer` / `analyst` | PSI/KS feature drift, demand shift, realized error (`AWAITING_ACTUALS`) & retraining |
| `GET /api/v1/system/metrics` | `viewer` | OpenTelemetry counters, latency stats, worker depth & RBAC audit log |

---

## Stage 4: Data Engineering & Machine Learning Internals

### 4.1 PySpark Architecture, Partitions & Transformations
- **Execution Topology**: PySpark coordinates a JVM **Spark Driver** (hosting `SparkContext`, Catalyst SQL planner, and DAG scheduler) with worker threads/executors (`SPARK_MASTER=local[4]`). Pure Spark SQL / DataFrame expressions (`F.lag`, `F.avg`, `F.sha2`, `F.when`) execute **100% inside the JVM** via Tungsten bytecode generation without serializing row objects back and forth to Python UDFs.
- **Narrow vs. Wide Transformations**:
  - *Narrow* (`filter`, `withColumn`, `select`): Each output partition depends on at most one input partition — pipelined in memory with zero network/disk shuffle.
  - *Wide* (`join`, `groupBy`, `dropDuplicates`, `Window.partitionBy("series_id")`): Requires shuffling records by key hash across `spark.sql.shuffle.partitions` (`8` locally) so all dates for a given `series_id` co-locate in one partition sorted chronologically.

### 4.2 Delta Lake ACID Transactions & Medallion Guarantees
Plain Parquet directories lack atomic multi-file commits: a crashed Spark job leaves partial `.parquet` files behind. **Delta Lake (`3.2.1`)** wraps Parquet data files with an ordered transaction log (`_delta_log/00000000000000000000.json`, `000001.json`, ...):
1. **Atomicity & Snapshot Isolation**: Readers consult `_delta_log` to read a consistent snapshot version while concurrent writers stage new Parquet files and commit a single atomic `AddFile`/`RemoveFile` JSON entry.
2. **Idempotent Upserts (`MERGE INTO`)**: In `pipelines/bronze_ingestion.py`, `silver_validation.py`, and `features/gold_features.py`, `DeltaTable.forPath(...).merge(...)` matches natural keys (`_raw_record_hash` or `(series_id, event_date)`), guaranteeing repeated executions produce zero duplicate rows.
3. **Schema Enforcement & Evolution**: Unintended corrupt rows (`sales_qty < 0`, malformed ISO dates) are routed to `silver/quarantine`, while additive Gold feature columns evolve cleanly under `autoMerge` (verified in `test_delta_schema_evolution_on_gold_table`).

### 4.3 Strict Anti-Leakage Feature Engineering
In `features/gold_features.py`, every historical window is bounded at **`-1` (yesterday), never `0` (today)**:
```python
w_ord = Window.partitionBy("series_id").orderBy("event_date")
w_prev_7 = w_ord.rowsBetween(-7, -1)   # Strictly [t-7 .. t-1], NEVER includes day t!
w_prev_28 = w_ord.rowsBetween(-28, -1) # Strictly [t-28 .. t-1]
```
Furthermore, `FEATURE_AVAILABILITY_CONTRACT` partitions features into:
- `STATIC_ENTITY_METADATA` (`cat_code`, `dept_code`, `store_code`, `state_code`, `item_hash_bucket`)
- `KNOWN_FUTURE_AT_ORIGIN` (`day_of_week`, `month`, Fourier `sin_day_of_year`/`cos_day_of_year`, `is_holiday_event`, `snap_active`, and pre-committed `known_promo_flag`)
- `HISTORICAL_OBSERVED_AT_ORIGIN` (`lag_1`, `lag_7`, `lag_14`, `lag_28`, `rolling_mean_7/14/28`, `rolling_std_7/14/28`, `demand_trend_7_28`, `rolling_zero_rate_28`, `adi_trailing_56`, `days_since_last_sale`, `lag_price_1`)

### 4.4 Gradient Boosted Decision Trees (`HistGB`, `XGBoost`, `LightGBM`)
Additive tree ensembles build $F_M(x) = \sum_{m=1}^M \eta f_m(x)$ sequentially:
- **XGBoost (`2.1.2`)**: Uses second-order Taylor expansion of the loss using first gradients $g_i = \partial_{\hat{y}} \ell(y_i, \hat{y}_i)$ and Hessians $h_i = \partial^2_{\hat{y}} \ell(y_i, \hat{y}_i)$, scoring candidate histogram splits via regularized gain:
  $$\mathcal{G} = \frac{1}{2}\left[\frac{G_L^2}{H_L + \lambda} + \frac{G_R^2}{H_R + \lambda} - \frac{(G_L + G_R)^2}{H_L + H_R + \lambda}\right] - \gamma$$
  with depth-wise (`max_depth=6`) tree growth and `min_child_weight` Hessian regularization.
- **LightGBM (`4.5.0`)**: Grows trees **leaf-wise (best-first)** up to `num_leaves=63`, accelerating split finding via histogram subtraction and bundling sparse one-hot/indicator features. Crucially, configuring **`objective='tweedie'` (`tweedie_variance_power=1.2`)** models compound Poisson-Gamma retail count distributions (point mass at zero + skewed positive counts) while preserving calibrated conditional means — avoiding the severe negative bias of `objective='mae'` (`LightGBM_L1_MedianBiased`).
- **HistGradientBoosting (`scikit-learn 1.5.2`)**: Native 256-bin histogram GBDT supporting both squared error point forecasts and exact quantile pinball loss ($\alpha \in \{0.10, 0.90\}$) for `P10–P90` prediction intervals.

---

## Stage 5: Time-Series Evaluation & Backtesting Methodology

### 5.1 Rolling-Origin vs. Fixed-Origin Multi-Day Forecasting
1. **Chronological Population Isolation**: `Train` $\prec$ `3 Rolling Validation Origins (each 28 days)` $\prec$ `Frozen Untouched Test Window (final 28 days, SHA-256 hashed)`.
2. **Rolling 1-Day-Ahead (`rolling_1d`)**: Origin advances daily ($t-1 \rightarrow t$). Useful for overnight store replenishment, but **unrealistic** for 2-to-4 week procurement lead times.
3. **Fixed-Origin Multi-Day (`fixed_origin_multiday`, $h \in \{1 \dots 28\}$)**: Standing at $t_0$, all `HISTORICAL_OBSERVED_AT_ORIGIN` features remain frozen at $t_0$ while `horizon_days = h` and target-date `KNOWN_FUTURE_AT_ORIGIN` calendar covariates step across $t_0 + 1 \dots t_0 + 28$. Zero observations from $t > t_0$ ever leak into the horizon.

### 5.2 Exact Metric Formulas & Denominator Discipline
- **MAE**: $\frac{1}{N} \sum_{i=1}^N |y_i - \hat{y}_i|$
- **RMSE**: $\sqrt{\frac{1}{N} \sum_{i=1}^N (y_i - \hat{y}_i)^2}$
- **WAPE (Volume-Weighted Ratio of Sums)**:
  $$\text{WAPE} = \frac{\sum_{i=1}^N |y_i - \hat{y}_i|}{\sum_{i=1}^N |y_i|}$$
  *Why never average item MAPEs?* If SKU A sells `1` unit (forecast `2` $\rightarrow 100\%$ error) and SKU B sells `99` units (forecast `99` $\rightarrow 0\%$ error), unweighted mean MAPE claims `50%` error when actual unit error across the store is `1 / 100 = 1.0%` (and when $y_i = 0$, item MAPE divides by zero!).
- **Signed Forecast Bias**:
  $$\text{Bias} = \frac{\sum_{i=1}^N (\hat{y}_i - y_i)}{\sum_{i=1}^N y_i}$$
  Negative values denote systematic **underforecasting**; positive values denote **overforecasting**.
- **MASE & RMSSE**: Scale per-series test MAE and RMSE by in-sample training 7-day seasonal naive MAE and 1-day naive MSE respectively, enabling scale-free aggregation across slow-moving hobbies items and high-velocity foods.
- **Moving-Block Bootstrap Uncertainty**: Resamples contiguous 7-day calendar blocks across all 300 series jointly (`200` replicates), preserving both cross-store demand correlation and weekly autocorrelation to estimate 95% confidence intervals.

---

## Stage 6: Deployment, Batch Inference & MLOps Governance

- **MLflow Tracking & Registry**: Records dataset version, frozen test SHA-256, feature configuration hash, Git commit SHA, locked package versions, hyperparameters, validation/test metrics, and model artifact SHA-256.
- **Non-Bypassable Quality Gates**: Before any model can transition to `CHAMPION` (`is_production_default=True`), `promote_model_version()` verifies:
  1. `validation_wape <= max_wape`
  2. `relative_wape_gain_vs_best_baseline >= 2.0%`
  3. `validation_mase < 1.0`
  4. `|signed_bias| <= 8.0%` AND `signed_bias >= -8.0%`
  5. `silver_data_completeness >= 98.0%`
- **Idempotent Async Batch Worker**: FastAPI enqueues `background_jobs` (`HTTP 202`), claimed via PostgreSQL `FOR UPDATE SKIP LOCKED`. Predictions persist through atomic `INSERT ... ON CONFLICT (series_id, forecast_origin, target_date, model_version_id) DO UPDATE`, rolling back completely on mid-batch interruption and reporting `model_execution_ms` separately from `total_batch_processing_ms`.

---

## Stage 7: Monitoring, Incident Management & Stochastic Inventory Impact

### 7.1 Three-Layer Drift & Performance Taxonomy
1. **Feature Drift (Measurable Immediately at Inference)**: Population Stability Index ($\text{PSI} = \sum (p_{\text{cur}} - p_{\text{ref}})\ln(p_{\text{cur}}/p_{\text{ref}})$) and Kolmogorov-Smirnov test across lag, rolling mean, price, and promo covariates.
2. **Demand Drift (Measurable Once Sales Arrive)**: Shift in realized daily sales mean, dispersion, and zero-sale intermittency rate.
3. **Realized Performance Degradation vs. `AWAITING_ACTUALS`**: When forecasting future dates whose POS outcomes have not yet arrived, the monitor explicitly reports `status = "AWAITING_ACTUALS"` rather than dividing by nulls or stale actuals. When triggers fire, `retraining_policy` flags `RETRAIN_CANDIDATE_TRIGGERED` with `auto_promote_allowed = False`.

### 7.2 Stochastic `(R, s, S)` Inventory Policy Simulation
Under periodic review cadence $R$ and supplier lead time $L$:
- **Safety Stock**: $SS_s = z_{\alpha} \cdot \hat{\sigma}_{s} \sqrt{L + R}$ (where $\hat{\sigma}_s$ derives from the model's `P10–P90` prediction spread).
- **Reorder Point & Order-Up-To**: $s_s = \hat{D}_{s, L} + SS_s$ and $S_s = \hat{D}_{s, L+R} + SS_s$.
- Comparing Baseline vs. Champion ML vs. Rejected Underforecasting L1 policies across **identical Monte Carlo demand scenarios (`seed=42`)** demonstrates why balanced directional bias + tighter error bounds improve **Fill Rate** and **Cycle Service Level** while balancing **Holding Cost** against **Shortage Penalty** — all transparently labeled **`SIMULATED`** across APIs, reports, and UI views.
