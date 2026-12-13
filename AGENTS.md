# AGENTS.md — Engineering Operating Charter & Verification Rules

## 1. Project Identity & Non-Misrepresentation Policy
- **Project**: Enterprise Retail Demand Intelligence (`retail-demand-intelligence`)
- **Domain**: Multi-store retail & front-of-store consumables supply chain forecasting and stochastic inventory optimization.
- **Strict Independence Rule**: This repository is an independent engineering implementation built on the public **M5 Forecasting - Accuracy** dataset (and a deterministic MIT/CC0 CI fixture). Publicly documented retail and pharmacy supply chain problems serve strictly as industry context. **Never** represent dataset measurements, model improvements, or simulated inventory outcomes as Walgreens employment achievements or live corporate cost reductions.

## 2. Core Architectural & Modeling Guardrails
1. **Observed Sales != Unconstrained Demand**: Because M5 lacks historical on-hand stock and stockout indicators, zero-sale observations cannot separate zero customer arrivals from shelf stockouts. Code, API responses, and documentation must preserve this distinction.
2. **Forecast-Origin Information Discipline**:
   - All lag features (`lag_1`, `lag_7`, `lag_14`, `lag_28`) and rolling statistics (`rolling_mean_*`, `rolling_std_*`) **must** be strictly shifted so predictions made from forecast origin $t_0$ for horizon $h \ge 1$ never inspect sales from $t > t_0$.
   - Known-future covariates (calendar day-of-week, month, statutory holidays, state SNAP schedules, and pre-committed price promotions known at $t_0$) are separated explicitly from unannounced future price drops.
   - Multi-horizon evaluation (`h in {1, 7, 14, 28}`) must distinguish rolling 1-day-ahead forecasting from fixed-origin multi-day forecasting.
3. **Fair Statistical Baselines**:
   - Seasonal Naive ($y_{t-7}$ / $y_{t-7 \lceil h/7 \rceil}$), Moving Average (trailing 28-day mean at $t_0$), and Exponential Smoothing (Holt-Winters / Simple Exponential Smoothing fallback for intermittent series) receive the exact same forecast origins, historical windows, and test periods as ML models (`HistGradientBoosting`, `XGBoost`, `LightGBM`).
4. **Accuracy + Directional Bias Quality Gates**:
   - Lower WAPE/MAE/RMSE alone is insufficient for production promotion. A challenger exhibiting unacceptable systematic underforecasting (`signed_bias < -0.08`) or excessive absolute bias (`|signed_bias| > 0.08`) **must** fail the automated promotion gate unless explicitly remediated.
5. **PySpark & Delta Lake Honesty**:
   - Local Medallion (`Bronze -> Silver -> Gold`) pipelines execute on **local PySpark 3.5.3 + Delta Lake 3.2.1** (`SPARK_MASTER=local[*]`). Local Spark execution must **never** be described as an active Azure Databricks deployment. Azure Databricks integration artifacts under `infra/databricks/` are clearly classified as *Proposed / Ready-for-Authorized-Cloud Infrastructure*.
6. **Separated Stochastic Inventory Simulation**:
   - Inventory policies (`(R, s, S)` / `(s, Q)` reorder point + safety stock) run in `inventory_simulation/` on explicitly documented synthetic replenishment parameters (lead times, holding costs, shortage penalties, starting stock) using identical demand realizations and random seeds across baseline vs. ML forecasts. All outputs carry `is_simulated: true`.
7. **Security & Production Fail-Closed Defaults**:
   - Role-Based Access Control (`viewer`, `analyst`, `model_reviewer`, `administrator`) enforces least privilege.
   - `APP_ENV=production` fails closed at startup if `ENABLE_DEMO_AUTH=true`, `AUTH_MODE != "jwt_rbac"`, or `JWT_SECRET_KEY` is weak/default.
   - Model artifact loading verifies SHA-256 checksums recorded in PostgreSQL/MLflow registry metadata and rejects arbitrary filesystem paths.

## 3. Verification Before Completion
No phase may be marked `EXECUTED & VERIFIED` in `PROJECT_STATE.md` until:
- Real commands execute with zero unhandled errors;
- Quantitative outputs (row counts, durations, SHA-256 manifests, WAPE/MAE/RMSE/Bias/MASE/RMSSE, test pass counts) are persisted to `results/`;
- Automated tests (`pytest`, leakage guards, RBAC checks, frontend `npm run build` & `tsc --noEmit`) pass;
- Incremental Git commits record verifiable milestones without staging restricted M5 raw CSV/ZIP files or secrets.
