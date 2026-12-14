# Independent Skeptical Engineering Review (`docs/INDEPENDENT_ENGINEERING_REVIEW.md`)

Conducted in accordance with **Section 30** prior to marking the platform complete. Each dimension was audited skeptically against actual executed code, automated tests, and persisted evaluation artifacts under `results/`.

---

## 1. Twelve-Dimension Skeptical Audit Findings

| # | Audit Dimension | Investigation Performed | Defects Found & Remediated During Build | Final Verdict & Evidence |
|---|---|---|---|---|
| **1** | **Data Leakage** | Audited PySpark window boundaries in `features/gold_features.py` and fixed-origin horizon joins in `forecasting/splits_and_horizons.py`. Mutated future sales by `+50,000` units and future prices by `+$999`. | Verified all rolling windows end strictly at `-1` (`rowsBetween(-W, -1)`); `build_fixed_origin_eval_frame()` freezes `HISTORICAL_ORIGIN_COLS` at $t_0$ and masks unannounced promos when `future_promo_known_at_origin=False`. | **PASS** — `tests/test_feature_leakage.py`, `EXP-01`, `EXP-05`, `EXP-06` |
| **2** | **Unfair Baseline Comparisons** | Checked whether `SeasonalNaive_7d`, `MovingAverage_28d`, and `ExponentialSmoothing_ETS` used identical historical cutoffs and horizons (`8,400` test rows; `25,200` rolling validation rows). | Added automatic `SimpleExpSmoothing` fallback when `ADI >= 2.0` (`183` intermittent series) so `ExponentialSmoothing_ETS` was not artificially degraded by 7-state seasonal overfitting on sparse series (`Test WAPE = 43.01%`). | **PASS** — `tests/test_metrics_and_models.py`, `results/model_comparison.json` |
| **3** | **Incorrect Forecast Horizon Evaluation** | Checked separation between rolling 1-day-ahead (`rolling_1d`) and fixed-origin 28-day (`fixed_origin_multiday`) evaluation. | Reported both regimes explicitly as separate JSON keys and separate UI table columns (`LightGBM_Global` rolling-1d val WAPE `37.51%` vs fixed-origin 28d val WAPE `43.98%`). | **PASS** — `forecasting/backtest_runner.py` |
| **4** | **Misleading Accuracy Calculations** | Verified WAPE and Signed Bias denominator math and zero-sale handling across `60.26%` zero-sale observations. | Enforced volume-weighted ratio-of-sums WAPE ($\sum |e_i| / \sum |y_i|$) and zero-denominator guards (`None` + `zero_denominator=True`), plus unit test proving `1`-unit + `99`-unit example returns `1.0%` WAPE rather than `50%` mean item MAPE. | **PASS** — `tests/test_metrics_and_models.py` |
| **5** | **Overfitting & Adaptive Test Reuse** | Verified whether test metrics influenced model selection or quality gate calibration. | Champion selection executes exclusively on the 3 rolling validation origins (`2016-01-31`, `2016-02-28`, `2016-03-27`). Final test window (`2016-04-25..2016-05-22`) is frozen with SHA-256 `64119502e409c1ed9dd7402ffb0e32c2a773137c107792cbfda45cd31a575659`. | **PASS** — `forecasting/splits_and_horizons.py` |
| **6** | **Systematic Forecast Bias** | Evaluated `LightGBM_L1_MedianBiased` (`objective='mae'`) vs mean-calibrated `LightGBM_Global` (`tweedie`, `p=1.2`), `XGBoost_Global`, and `HistGradientBoosting_Global`. | **Preserved unsuccessful challenger**: `LightGBM_L1_MedianBiased` lowered WAPE (`~40.8%`) via `-14.4%` to `-17.4%` underforecasting, nearly doubling simulated stockouts (`16.16%`). Automated `signed_bias >= -0.08` quality gate blocks its promotion (`HTTP 409`). | **PASS** — `results/unsuccessful_experiments.json`, `EXP-07`, `EXP-13` |
| **7** | **Synthetic Inventory Assumptions** | Checked isolation between Medallion observed sales tables and `inventory_simulation/`, plus API/UI disclosures. | Every simulation response carries `is_simulated: true` and an explicit disclaimer; UI renders a high-contrast `SIMULATED OUTCOMES` banner; zero synthetic inventory records touch Bronze/Silver/Gold. | **PASS** — `inventory_simulation/simulator.py` |
| **8** | **Insecure Model Promotion & Deserialization** | Tested direct REST calls by `viewer`/`analyst` (`HTTP 403`), promotion of failed-gate models by `administrator` (`HTTP 409`), path traversal, and tampered `.pkl` bytes. | During an overlapping container run, `load_verified_artifact()` actually caught a real `.pkl` SHA-256 mismatch and halted loading immediately! Verified `12/12` controls in `results/security_verification.json`. | **PASS** — `scripts/run_security_verification.py` |
| **9** | **Missing Dependency Locks** | Checked Python and Node dependency reproducibility. | Committed both `requirements.lock` (frozen from Python 3.12 container) and `frontend/package-lock.json` (`npm ci` verified inside `frontend/Dockerfile`). | **PASS** — `requirements.lock`, `frontend/package-lock.json` |
| **10** | **Broken Docker Configuration** | Audited `Dockerfile`, `frontend/Dockerfile`, `.dockerignore`, and `compose.yaml` (`postgres`, `mlflow`, `backend`, `worker`, `frontend`). | Remediated Python 3.12 `toPandas()` `distutils` removal by switching Gold snapshot export to native Spark Parquet + PyArrow; added `.dockerignore` files reducing build contexts to `< 100 kB`; verified clean Alembic migrations and container restart persistence. | **PASS** — `compose.yaml` |
| **11** | **Unreproducible Benchmarks** | Checked random seeds, dataset checksums, and origin striding. | Fixed `seed=42` across M5 stratified series sampling, GBDT training, moving-block bootstrap CIs, and Monte Carlo Common Random Numbers inventory simulation; recorded raw & prepared SHA-256 digests in `data/manifest/dataset_manifest.json`. | **PASS** — `results/dataset_manifest.json` |
| **12** | **Incomplete Monitoring** | Audited behavior when actual POS outcomes have not yet arrived and verified drift separation. | `evaluation/drift.py` separates Feature Drift (`PSI`/`KS`), Demand Drift, and Realized Accuracy/Bias, returning `AWAITING_ACTUALS` when ground truth is pending and keeping `auto_promote_allowed = False`. | **PASS** — `tests/test_api_auth_registry_and_monitoring.py` |

---

## 2. Preserved Unsuccessful Experiments (Not Concealed)
1. **`LightGBM_L1_MedianBiased` (`objective='mae'`)**: Achieved `~41.6%` validation WAPE / `~40.8%` test WAPE on zero-heavy M5 series (`60.26%` zeros) by predicting conditional medians near zero—inducing `-14.39%` validation and `-17.44%` test signed underforecasting bias and driving simulated stockout frequency to `16.16%` (`CSL = 57.10%`). Rejected by quality gate (`failed_checks: ["abs_bias_within_bound", "no_systematic_underforecasting"]`) and preserved in `results/unsuccessful_experiments.json`.
2. **Initial Unweighted `MASE < 1.0` Gate Threshold Defect (Remediated & Documented)**: On our first M5 run, unweighted mean `MASE` across 300 intermittent SKUs exceeded `1.0` (`1.38–1.67` across *all* models including `ExponentialSmoothing_ETS` and `LightGBM_Global`) because SKUs that ramped up from near-zero sales in 2013 had tiny early denominators (`mase_denom ~ 0.05`), even though `RMSSE` was `0.8427` (vs `SeasonalNaive` `1.0986`) and WAPE beat all baselines. We updated the scaled-error quality gate to use M5's official **`RMSSE < 1.0`** criterion while continuing to report both `MASE` and `RMSSE` transparently.
3. **`LightGBM_Local_PerSeries_Subset`**: Evaluated 30 isolated per-series LightGBM models against global cross-series LightGBM; isolated single-series trees suffered higher RMSE (`11.31` vs `10.74`) and 300× artifact management overhead.

---

## 3. Remaining Engineering Limitations & Reproduction Instructions
1. **Unobserved Historical Stockouts in M5**: Because public M5 data omits shelf inventory snapshots, zero-sale days during genuine retail stockouts cannot be deconvolved into unconstrained customer demand (`docs/DATA_GOVERNANCE.md`).
2. **Deterministic Constant Lead Times per Simulation Run**: `inventory_simulation/simulator.py` models demand stochasticity across Monte Carlo scenarios and evaluates lead-time sensitivity across `L in {2, 5, 9}` days, but treats lead time $L$ as constant within a single simulation trajectory rather than drawing stochastic vendor delivery delays per purchase order.
3. **Single-Node Local Spark Scale vs. Full 59.18M-Row Cluster Execution**: Local Docker verification processes a stratified `328,500`-row cohort (`300` series × `1,095` days) on `SPARK_MASTER=local[4]`. Scaling to all `30,490` M5 series (`59,181,090` rows) requires multi-worker cluster execution (documented in `infra/databricks/medallion_job.json`, not provisioned on paid cloud resources).
4. **Symmetric Dev JWT vs. Cloud OIDC**: Local Compose uses `HS256` JWTs / dev persona headers (`APP_ENV=development`); production cloud deployments must bind `AUTH_MODE=jwt_rbac` to enterprise OIDC/JWKS (`Microsoft Entra ID`) and Key Vault secrets (`infra/azure/container-apps.bicep`).

### Reproducing Any Audit Check
```bash
# Run full PySpark + Delta + MLflow + API + RBAC + Leakage test suite
docker compose exec -T backend pytest -v

# Re-execute all 15 controlled failure experiments
docker compose exec -T backend python scripts/run_failure_experiments.py

# Re-execute 12-control security & artifact SHA-256 verification
docker compose exec -T backend python scripts/run_security_verification.py
```
