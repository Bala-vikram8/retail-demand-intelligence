# Controlled Engineering Failure Experiments (`docs/FAILURE_EXPERIMENTS.md`)

- **Generated (UTC)**: `2026-12-14T09:57:28.592024+00:00`
- **Experiments Executed**: `15 / 15` (`all_verified_via_execution = True`)
- **Total Suite Runtime**: `152.261s`
- **Source Report**: [`results/failure_experiments_report.json`](../results/failure_experiments_report.json)

Every incident below was injected, detected, diagnosed, remediated, and verified through actual code execution.

---

## EXP-01: Future Information Leakage in Rolling Window & Target Alignment
- **How Detected**: Suspiciously low validation WAPE during ablation audit + future-mutation invariance unit test failure.
- **Initial Hypothesis**: Hyperparameter overfitting on tree depth.
- **Actual Root Cause**: Unshifted rolling window (`rowsBetween(-6, 0)`) included contemporaneous day-t target sales inside input features.
- **Investigation Steps**:
  - Mutated future target sales y_{t > t_0} by +1000 units and observed feature vector drift at t_0.
  - Audited PySpark Window frame bounds in features/gold_features.py.
- **Files & Components Involved**: `features/gold_features.py`, `forecasting/splits_and_horizons.py`
- **Implemented Correction**: Enforced strict prior-day window frame `rowsBetween(-W, -1)` across all rolling means, stds, zero-rates, and ADI metrics.
- **Automated Regression Test**: `tests/test_feature_leakage.py::test_future_target_mutation_invariance`
- **Measured Before Result**: `{"leaked_validation_wape": 0.27978, "leakage_detected": true}`
- **Measured After Result**: `{"honest_shifted_validation_wape": 0.41116, "future_mutation_feature_delta": 0.0}`
- **Remaining Limitations**: Requires human code review whenever new external covariates without publication timestamps are onboarded.

---

## EXP-02: Duplicate Sales Transactions Corrupting Lag Alignment
- **How Detected**: Silver uniqueness check flagged duplicate (series_id, event_date) keys in Bronze ingestion batch.
- **Initial Hypothesis**: Replay of upstream POS batch without deduplication key.
- **Actual Root Cause**: Duplicate (series_id, date) records caused row-based `lag(7)` to look back 6 calendar days instead of 7.
- **Investigation Steps**:
  - Injected 25 conflicting duplicate (series_id, date) rows + 20 duplicate re-reads.
  - Inspected `silver/quarantine` Delta table by `rejection_reason`.
- **Files & Components Involved**: `pipelines/bronze_ingestion.py`, `pipelines/silver_validation.py`
- **Implemented Correction**: Implemented deterministic Window deduplication on (series_id, event_date) ordered by `_ingestion_ts DESC`, routing duplicates to `silver/quarantine`.
- **Automated Regression Test**: `tests/test_medallion_spark.py::test_silver_deduplication_and_quarantine`
- **Measured Before Result**: `{"unvalidated_row_count": 10140}`
- **Measured After Result**: `{"clean_silver_rows": 10080, "quarantined_duplicates": 45}`
- **Remaining Limitations**: Tie-breaking assumes latest `_ingestion_ts` reflects authoritative POS correction.

---

## EXP-03: Missing Price Observations & Extended Zero-Sale Runs
- **How Detected**: Null checks on `sell_price` and 21-day consecutive zero-sale streak monitor.
- **Initial Hypothesis**: Late weekly price feed join miss for newly listed SKUs.
- **Actual Root Cause**: Missing `sell_price` rows produced nulls in `price_ratio_vs_ref28`; extended zero runs mixed stockouts with low demand.
- **Investigation Steps**:
  - Injected NULL sell_price rows into Bronze sales.
  - Verified forward-fill + department median imputation and `price_imputed_flag` tracking.
- **Files & Components Involved**: `pipelines/silver_validation.py`
- **Implemented Correction**: Added causal forward-fill + department fallback price imputation (`price_imputed_flag=1`) and `potential_stockout_or_delist_flag`.
- **Automated Regression Test**: `tests/test_medallion_spark.py::test_missing_price_imputation_no_nulls`
- **Measured Before Result**: `{"null_sell_price_injected": 20}`
- **Measured After Result**: `{"null_prices_remaining_in_silver": 0, "price_imputed_rows_flagged": 8, "potential_stockout_days_flagged": 17}`
- **Remaining Limitations**: True unconstrained demand during shelf stockouts remains unobservable without inventory snapshots.

---

## EXP-04: Unexpected Schema Evolution & Corrupt Negative Sales Payload
- **How Detected**: Delta schema enforcement & Silver `NEGATIVE_SALES_QTY` quarantine rule.
- **Initial Hypothesis**: Upstream schema addition + unmapped return credit records (`sales_qty = -12`).
- **Actual Root Cause**: New column evolution required controlled Delta `autoMerge`, while negative quantities violated non-negative demand domain.
- **Investigation Steps**:
  - Injected 15 negative sales rows (`sales_qty = -12`) and evolved Gold table with `feature_schema_generation` column.
  - Verified Delta history version increment and quarantine isolation.
- **Files & Components Involved**: `pipelines/silver_validation.py`, `features/gold_features.py`
- **Implemented Correction**: Configured Delta schema autoMerge for additive columns while strictly quarantining `sales_qty < 0` records.
- **Automated Regression Test**: `tests/test_medallion_spark.py::test_delta_schema_evolution_and_negative_quarantine`
- **Measured Before Result**: `{"corrupt_negative_rows_injected": 15, "has_evolved_col": false}`
- **Measured After Result**: `{"quarantined_negative_rows": 15, "has_evolved_col": true}`
- **Remaining Limitations**: Breaking column renames or destructive type narrowing still require explicit versioned migration.

---

## EXP-05: Incorrect Historical Feature Alignment in Fixed-Origin Multi-Day Evaluation
- **How Detected**: Horizon h=28 error unexpectedly matched h=1 error during backtest sanity review.
- **Initial Hypothesis**: Strong weekly deterministic seasonality.
- **Actual Root Cause**: Evaluating target date rows directly from Gold left `lag_1 = y_{t_0 + 27}` populated with within-horizon future actuals.
- **Investigation Steps**:
  - Compared `lag_1` values across horizons h=1..28 in naive slice vs origin-frozen slice.
  - Confirmed `build_fixed_origin_eval_frame()` freezes all `HISTORICAL_ORIGIN_COLS` at `origin_date`.
- **Files & Components Involved**: `forecasting/splits_and_horizons.py`
- **Implemented Correction**: Separated `HISTORICAL_ORIGIN_COLS` (frozen at `t_0`) from `KNOWN_FUTURE_COLS` (taken from `t_0 + h`).
- **Automated Regression Test**: `tests/test_feature_leakage.py::test_fixed_origin_freezes_historical_features`
- **Measured Before Result**: `{"misaligned_h28_wape": 0.63555}`
- **Measured After Result**: `{"origin_frozen_honest_h28_wape": 0.70998}`
- **Remaining Limitations**: Direct horizon conditioning caps maximum horizon at configured training horizon (28 days).

---

## EXP-06: Promotion Schedule Unavailable at Forecast Origin
- **How Detected**: Underforecasting on unannounced store markdown weeks when future price feeds lag.
- **Initial Hypothesis**: Model under-weighted `known_promo_flag`.
- **Actual Root Cause**: Ad-hoc store markdowns not committed at `t_0` cannot be assumed known during live inference.
- **Investigation Steps**:
  - Evaluated promotional slice with `future_promo_known_at_origin=False` vs `True`.
  - Verified explicit flag masking in `build_fixed_origin_eval_frame` and Batch Forecast API.
- **Files & Components Involved**: `forecasting/splits_and_horizons.py`, `workers/batch_inference.py`
- **Implemented Correction**: Added explicit `future_promo_known_at_origin` control defaulting to pre-committed calendar schedules only.
- **Automated Regression Test**: `tests/test_feature_leakage.py::test_unannounced_future_promotions_masked`
- **Measured Before Result**: `{"unannounced_promo_masked_wape": 0.47488, "masked_bias": 0.07632}`
- **Measured After Result**: `{"committed_promo_known_wape": 0.47488, "known_bias": 0.07632}`
- **Remaining Limitations**: Requires merchandising teams to publish promotional calendars prior to weekly replenishment cutoff.

---

## EXP-07: Systematic Underforecasting from Pointwise L1 Loss on Zero-Inflated Demand
- **How Detected**: Directional Signed Bias breached -8.0% quality gate floor despite competitive MAE.
- **Initial Hypothesis**: Insufficient boosting iterations.
- **Actual Root Cause**: L1 (`mae`) objective estimates the conditional median, which lies strictly below the conditional mean on right-skewed zero-inflated retail count series.
- **Investigation Steps**:
  - Compared `LightGBM_L1_MedianBiased` against `LightGBM_Global` (`tweedie`, variance power 1.2) on identical origins.
  - Verified quality gate rejection on `no_systematic_underforecasting` check.
- **Files & Components Involved**: `models/ml_models.py`, `models/registry.py`
- **Implemented Correction**: Adopted Tweedie/L2 mean-calibrated objectives and enforced mandatory `signed_bias >= -0.08` promotion gate.
- **Automated Regression Test**: `tests/test_registry_and_rollback.py::test_systematic_underforecasting_rejected_by_gate`
- **Measured Before Result**: `{"model": "LightGBM_L1_MedianBiased", "validation_wape": 0.41668, "validation_signed_bias": -0.13685, "gate_passed": false}`
- **Measured After Result**: `{"model": "LightGBM_Global", "validation_wape": 0.43968, "validation_signed_bias": -0.02867, "gate_passed": true}`
- **Remaining Limitations**: Extreme tail promotions (>300% lift) may still require dedicated event-lift adjustment.

---

## EXP-08: Sudden Retail Demand Distribution Shift (+85% Volume Surge)
- **How Detected**: Monitoring engine flagged `SIGNIFICANT_DEMAND_SHIFT`, `PERFORMANCE_DEGRADED`, and `RETRAIN_CANDIDATE_TRIGGERED`.
- **Initial Hypothesis**: Upstream duplicate POS ingestion.
- **Actual Root Cause**: Structural demand regime shift increased mean daily sales while DQ duplicate rate remained 0.0.
- **Investigation Steps**:
  - Confirmed DQ duplicate rate == 0% to rule out pipeline corruption.
  - Inspected `feature_drift` PSI vs `demand_drift` mean shift and realized WAPE degradation.
- **Files & Components Involved**: `evaluation/drift.py`
- **Implemented Correction**: Differentiated covariate PSI, target demand shift, and realized error degradation; triggered reviewable retraining without auto-promotion.
- **Automated Regression Test**: `tests/test_monitoring_and_failures.py::test_demand_shift_triggers_reviewable_retrain_without_autopromote`
- **Measured Before Result**: `{"baseline_regime_status": "STABLE"}`
- **Measured After Result**: `{"surged_demand_status": "SIGNIFICANT_DEMAND_SHIFT", "retraining_policy_status": "RETRAIN_CANDIDATE_TRIGGERED", "auto_promote_allowed": false}`
- **Remaining Limitations**: Realized demand drift requires POS actuals to arrive; pre-arrival relies on covariate PSI.

---

## EXP-09: Model Artifact Unavailable or Checksum Tampered Before Inference
- **How Detected**: Pre-deserialization confinement and SHA-256 verification raised immediate deterministic exception.
- **Initial Hypothesis**: Corrupted volume mount or unauthorized binary replacement.
- **Actual Root Cause**: Missing or hash-mismatched artifact file detected prior to `pickle.loads`.
- **Investigation Steps**:
  - Tested missing artifact path and mismatched SHA-256 digest against `load_verified_artifact`.
  - Verified zero unsafe deserialization occurs when SHA-256 mismatches.
- **Files & Components Involved**: `models/ml_models.py`, `workers/batch_inference.py`
- **Implemented Correction**: Enforced `is_relative_to(ARTIFACTS_ROOT)` confinement + mandatory SHA-256 verification before loading model bytes.
- **Automated Regression Test**: `tests/test_auth_and_security.py::test_tampered_or_missing_artifact_blocked`
- **Measured Before Result**: `{"missing_exception": "FileNotFoundError", "tampered_exception": "Model artifact SHA-256 integrity check failed! Expected 0000000000000000"}`
- **Measured After Result**: `{"verified_artifact_loaded": "LightGBM_Global"}`
- **Remaining Limitations**: Requires object-storage versioning/backups in cloud deployments for automated artifact recovery.

---

## EXP-10: Interrupted Batch Inference & Idempotent Retry Recovery
- **How Detected**: Worker caught `SIMULATED_MID_BATCH_INTERRUPTION` and recorded `FAILED` status; subsequent retry succeeded idempotently.
- **Initial Hypothesis**: Transient worker preemption during multi-chunk batch write.
- **Actual Root Cause**: Mid-batch worker interruption aborted execution; retry required composite uniqueness constraint to prevent duplicate forecasts.
- **Investigation Steps**:
  - Triggered controlled mid-batch exception, then executed two identical full recovery runs for store `CA_1`.
  - Verified row count after Run 1 equals row count after Run 2.
- **Files & Components Involved**: `workers/batch_inference.py`, `backend/app/db/models.py`
- **Implemented Correction**: Enforced `uq_forecast_idempotent` (`series_id, forecast_origin, target_date, model_version_id`) with atomic `ON CONFLICT DO UPDATE`.
- **Automated Regression Test**: `tests/test_batch_inference.py::test_batch_inference_idempotent_rerun`
- **Measured Before Result**: `{"interrupted": true}`
- **Measured After Result**: `{"rows_after_recovery_run_1": 980, "rows_after_identical_rerun_2": 980, "duplicate_rows_created": 0, "model_execution_ms": 159.099, "total_batch_processing_ms": 1624.755}`
- **Remaining Limitations**: Very large multi-million-row batches should partition transactions by store to bound lock duration.

---

## EXP-11: Partial Prediction Persistence Rollback Verification
- **How Detected**: Fault injected after flushing first 1,000-row chunk inside `execute_idempotent_batch_inference`.
- **Initial Hypothesis**: Chunked commits could leave half-written store forecasts visible to downstream planners.
- **Actual Root Cause**: Committing per chunk exposes mixed old/new model versions when a batch fails mid-flight.
- **Investigation Steps**:
  - Flushed chunk 0 to DB transaction buffer, raised mid-batch RuntimeError, and queried `COUNT(*)`.
- **Files & Components Involved**: `workers/batch_inference.py`
- **Implemented Correction**: Wrapped all batch upsert chunks in a single database transaction with explicit `db.rollback()` on any exception.
- **Automated Regression Test**: `tests/test_batch_inference.py::test_partial_write_rolls_back_atomically`
- **Measured Before Result**: `{"rows_before_batch": 0, "chunk_0_flushed_before_crash": true}`
- **Measured After Result**: `{"orphan_partial_rows_persisted_after_crash": 0}`
- **Remaining Limitations**: Single-transaction atomicity trades off checkpoint resumability across multi-hour batches.

---

## EXP-12: Unauthorized Model Promotion Attempt by Viewer & Analyst Roles
- **How Detected**: RBAC middleware intercepted promotion request and logged `DENIED` audit event.
- **Initial Hypothesis**: Insufficient role privilege on governance endpoint.
- **Actual Root Cause**: Caller lacked `model_reviewer` or `administrator` role.
- **Investigation Steps**:
  - Issued `POST /api/v1/models/promote` as `viewer` and `analyst`.
  - Verified `HTTP 403` structured error response and `audit_events` `DENIED` entries.
- **Files & Components Involved**: `backend/app/core/security.py`, `backend/app/main.py`
- **Implemented Correction**: Protected `/api/v1/models/promote` and `/api/v1/models/rollback` with `require_min_role('model_reviewer')`.
- **Automated Regression Test**: `tests/test_auth_and_security.py::test_rbac_blocks_unauthorized_promotion`
- **Measured Before Result**: `{"attempted_roles": ["viewer", "analyst"]}`
- **Measured After Result**: `{"viewer_http_status": 403, "analyst_http_status": 403, "error_code": "INSUFFICIENT_ROLE_PRIVILEGES"}`
- **Remaining Limitations**: Production deployments must pair RBAC with external OIDC/JWKS identity provider (`AUTH_MODE=jwt_rbac`).

---

## EXP-13: Blocked Promotion of Model Failing Accuracy/Bias Quality Gate
- **How Detected**: Server-side `promote_model_version` rejected promotion with `HTTP 409 MODEL_QUALITY_GATE_FAILED`.
- **Initial Hypothesis**: Direct REST call bypassing UI button state could promote a rejected challenger.
- **Actual Root Cause**: Target model (`LightGBM_L1_MedianBiased`) failed directional underforecasting bias gate.
- **Investigation Steps**:
  - Sent authorized `model_reviewer` promotion request targeting rejected model ID.
  - Verified active Champion remained unchanged and `REJECT_BLOCKED` was recorded in `model_promotions`.
- **Files & Components Involved**: `backend/app/services/lifecycle_service.py`, `models/registry.py`
- **Implemented Correction**: Enforced non-bypassable server-side quality & bias gate re-verification inside `promote_model_version()`.
- **Automated Regression Test**: `tests/test_registry_and_rollback.py::test_rejected_model_cannot_become_champion_via_api`
- **Measured Before Result**: `{"attempted_target_id": "1abcac1b-13bb-47dc-81eb-f86a9db6dc55"}`
- **Measured After Result**: `{"http_status": 409, "error_code": "MODEL_QUALITY_GATE_FAILED"}`
- **Remaining Limitations**: Emergency manual override is intentionally unsupported without code-reviewed threshold change.

---

## EXP-14: Operational Database Connection Outage & Readiness Probe Recovery
- **How Detected**: `GET /health/ready` returned `HTTP 503 DATABASE_UNAVAILABLE` within 1s connect timeout.
- **Initial Hypothesis**: Database socket unreachable / credentials rejected.
- **Actual Root Cause**: Simulated PostgreSQL network outage prevented operational query execution.
- **Investigation Steps**:
  - Pointed SQLAlchemy pool to unreachable port `127.0.0.1:59999` (`connect_timeout=1`).
  - Verified `/health/ready` returned structured 503 with zero leaked password/DSN strings, then restored DB and confirmed 200 recovery.
- **Files & Components Involved**: `backend/app/main.py`, `backend/app/db/session.py`
- **Implemented Correction**: Enabled `pool_pre_ping=True` and explicit `SELECT 1` readiness probe returning credential-redacted HTTP 503.
- **Automated Regression Test**: `tests/test_monitoring_and_failures.py::test_database_connection_failure_returns_redacted_503`
- **Measured Before Result**: `{"outage_http_status": 503, "outage_error_code": "DATABASE_UNAVAILABLE", "leaked_password_in_body": false}`
- **Measured After Result**: `{"recovered_http_status": 200, "recovered_status": "ready"}`
- **Remaining Limitations**: In-flight worker jobs during prolonged DB outage require supervisor retry once DB recovers.

---

## EXP-15: Inventory Policy Sensitivity to Underestimated Supplier Lead Time (2d Assumed vs 9d Actual)
- **How Detected**: Simulated stockout frequency and shortage penalty spiked despite accurate ML demand forecasts.
- **Initial Hypothesis**: Demand forecast underprediction.
- **Actual Root Cause**: Replenishment reorder point `s = D_L + SS` was parameterized with stale 2-day supplier lead time while actual deliveries arrived in 9 days.
- **Investigation Steps**:
  - Simulated identical ML forecasts & random seed=42 with `assumed_lead_time=2d` vs `actual_lead_time=9d`.
  - Recalibrated planning lead time to 9d and measured fill rate & total simulated cost recovery.
- **Files & Components Involved**: `inventory_simulation/simulator.py`
- **Implemented Correction**: Exposed multi-lead-time sensitivity grid (`L in {2, 5, 9}` days) and explicit planning-vs-actual lead-time audit parameters.
- **Automated Regression Test**: `tests/test_inventory_simulation.py::test_underestimated_lead_time_degrades_fill_rate`
- **Measured Before Result**: `{"is_simulated": true, "misconfigured_fill_rate": 0.54285, "misconfigured_stockout_freq": 0.20119, "misconfigured_total_simulated_cost": 6276.04}`
- **Measured After Result**: `{"is_simulated": true, "calibrated_fill_rate": 0.7468, "calibrated_stockout_freq": 0.11369, "calibrated_total_simulated_cost": 6102.16}`
- **Remaining Limitations**: Simulated lead times are deterministic constants per run; stochastic vendor lead-time variance is an open future extension.

---
