"""
Data Quality, Feature Drift, Demand Distribution Drift, and Realized Forecast Performance Monitor.

Explicitly differentiates (Section 23):
1. Feature Drift (Population Stability Index PSI & two-sample Kolmogorov-Smirnov test on input covariates)
2. Demand Drift (Shift in target sales mean, dispersion, and zero-sale intermittency rate)
3. Realized Forecast Performance Degradation (WAPE & Signed Bias shift vs validation benchmark,
   explicitly returning `AWAITING_ACTUALS` when ground-truth outcomes have not yet arrived!)
4. Reviewable Retraining Trigger Policy (`auto_promote_allowed = False` always enforced).
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from evaluation.metrics import compute_core_metrics

MONITORED_FEATURES = [
    "lag_1",
    "rolling_mean_7",
    "rolling_mean_28",
    "rolling_std_28",
    "rolling_zero_rate_28",
    "lag_price_1",
    "price_ratio_vs_ref28",
    "known_promo_flag",
]


def compute_psi(reference: np.ndarray, current: np.ndarray, n_bins: int = 10) -> float:
    ref = np.asarray(reference, dtype=np.float64)
    cur = np.asarray(current, dtype=np.float64)
    ref = ref[np.isfinite(ref)]
    cur = cur[np.isfinite(cur)]
    if len(ref) < 10 or len(cur) < 10:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(ref, quantiles))
    if len(edges) <= 2:
        # Binary / low-cardinality fallback
        edges = np.array([-np.inf, np.median(ref), np.inf])
    else:
        edges[0] = -np.inf
        edges[-1] = np.inf

    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)

    eps = 1e-4
    ref_pct = np.maximum(ref_counts / max(len(ref), 1), eps)
    cur_pct = np.maximum(cur_counts / max(len(cur), 1), eps)
    psi_val = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))
    return round(max(0.0, psi_val), 5)


def classify_psi(psi_value: float) -> str:
    if psi_value >= 0.25:
        return "SIGNIFICANT_DRIFT"
    if psi_value >= 0.10:
        return "MODERATE_DRIFT"
    return "STABLE"


def evaluate_monitoring_and_drift(
    reference_df: pd.DataFrame,
    current_feature_df: pd.DataFrame,
    predictions_df: pd.DataFrame,
    dq_report: dict[str, Any],
    active_model_meta: dict[str, Any],
    batch_stats: dict[str, Any] | None = None,
) -> dict[str, Any]:
    now_dt = datetime.now(UTC)
    b_stats = batch_stats or {}

    # 1. Feature Drift (always measurable at inference time, even before actual sales arrive!)
    feature_drift_details: dict[str, Any] = {}
    max_psi = 0.0
    drifted_features: list[str] = []

    for col in MONITORED_FEATURES:
        if col in reference_df.columns and col in current_feature_df.columns:
            ref_vals = reference_df[col].dropna().to_numpy(dtype=np.float64)
            cur_vals = current_feature_df[col].dropna().to_numpy(dtype=np.float64)
            psi_v = compute_psi(ref_vals, cur_vals)
            ks_stat, ks_p = ks_2samp(ref_vals, cur_vals) if (len(ref_vals) > 5 and len(cur_vals) > 5) else (0.0, 1.0)
            status = classify_psi(psi_v)
            max_psi = max(max_psi, psi_v)
            if status != "STABLE":
                drifted_features.append(col)
            feature_drift_details[col] = {
                "psi": psi_v,
                "ks_statistic": round(float(ks_stat), 5),
                "ks_pvalue": round(float(ks_p), 6),
                "ref_mean": round(float(np.mean(ref_vals)), 4) if len(ref_vals) else 0.0,
                "cur_mean": round(float(np.mean(cur_vals)), 4) if len(cur_vals) else 0.0,
                "status": status,
            }

    overall_feature_drift_status = classify_psi(max_psi)

    # 2. Check whether ground-truth actual outcomes have arrived for `predictions_df`
    has_actual_col = "actual_sales" in predictions_df.columns
    realized_slice = (
        predictions_df[predictions_df["actual_sales"].notna()].copy()
        if has_actual_col
        else pd.DataFrame()
    )
    total_pred_rows = int(len(predictions_df))
    realized_rows = int(len(realized_slice))

    # 3. Demand Distribution Drift & Realized Forecast Performance
    ref_target_col = "actual_sales" if "actual_sales" in reference_df.columns else "sales_qty"
    ref_y = reference_df[ref_target_col].dropna().to_numpy(dtype=np.float64)

    if realized_rows == 0:
        demand_drift = {
            "status": "AWAITING_ACTUALS",
            "message": "Actual customer sales outcomes have not yet arrived for the active forecast horizon; demand distribution shift cannot yet be measured.",
            "realized_observation_count": 0,
        }
        performance_monitoring = {
            "status": "AWAITING_ACTUALS",
            "measurable": False,
            "message": "Actual outcomes have not arrived; realized model accuracy (WAPE, MAE, RMSE) and forecast bias cannot yet be measured.",
            "realized_rows": 0,
            "pending_actuals_rows": total_pred_rows,
        }
        perf_degraded = False
        demand_shifted = False
    else:
        cur_y = realized_slice["actual_sales"].to_numpy(dtype=np.float64)
        demand_psi = compute_psi(ref_y, cur_y)
        ref_mean = float(np.mean(ref_y)) if len(ref_y) else 0.0
        cur_mean = float(np.mean(cur_y))
        mean_rel_shift = (cur_mean - ref_mean) / max(ref_mean, 1e-6)
        ref_zero_rate = float(np.mean(ref_y == 0)) if len(ref_y) else 0.0
        cur_zero_rate = float(np.mean(cur_y == 0))

        demand_shifted = demand_psi >= 0.20 or abs(mean_rel_shift) >= 0.25
        demand_drift = {
            "status": "SIGNIFICANT_DEMAND_SHIFT" if demand_shifted else ("MODERATE_DEMAND_SHIFT" if demand_psi >= 0.10 else "STABLE"),
            "demand_psi": demand_psi,
            "reference_mean_daily_sales": round(ref_mean, 4),
            "current_mean_daily_sales": round(cur_mean, 4),
            "relative_mean_shift": round(mean_rel_shift, 5),
            "reference_zero_sales_rate": round(ref_zero_rate, 4),
            "current_zero_sales_rate": round(cur_zero_rate, 4),
            "realized_observation_count": realized_rows,
        }

        lo = realized_slice["lower_p10"].to_numpy() if "lower_p10" in realized_slice.columns else None
        hi = realized_slice["upper_p90"].to_numpy() if "upper_p90" in realized_slice.columns else None
        realized_metrics = compute_core_metrics(
            y_true=cur_y,
            y_pred=realized_slice["point_forecast"].to_numpy(dtype=np.float64),
            lower_p10=lo,
            upper_p90=hi,
        )

        baseline_val_wape = float(active_model_meta.get("validation_wape") or realized_metrics["wape"] or 0.5)
        realized_wape = float(realized_metrics["wape"] or 0.0)
        realized_bias = float(realized_metrics["signed_bias"] or 0.0)
        wape_degradation_ratio = (realized_wape - baseline_val_wape) / max(baseline_val_wape, 1e-6)

        perf_degraded = (wape_degradation_ratio > 0.15) or (abs(realized_bias) > 0.08)
        performance_monitoring = {
            "status": "PERFORMANCE_DEGRADED" if perf_degraded else "HEALTHY",
            "measurable": True,
            "realized_rows": realized_rows,
            "pending_actuals_rows": total_pred_rows - realized_rows,
            "validation_benchmark_wape": round(baseline_val_wape, 5),
            "realized_metrics": realized_metrics,
            "relative_wape_degradation_vs_validation": round(wape_degradation_ratio, 5),
            "bias_alert_triggered": abs(realized_bias) > 0.08,
        }

    # 4. Operational Telemetry & Model Age
    created_at_iso = active_model_meta.get("created_at_utc")
    if created_at_iso:
        try:
            created_dt = datetime.fromisoformat(str(created_at_iso).replace("Z", "+00:00"))
            model_age_days = max(0.0, round((now_dt - created_dt).total_seconds() / 86400.0, 2))
        except Exception:
            model_age_days = 0.0
    else:
        model_age_days = 0.0

    expected_series = int(dq_report.get("distinct_series", 0) or current_feature_df["series_id"].nunique())
    covered_series = int(predictions_df["series_id"].nunique()) if "series_id" in predictions_df.columns and total_pred_rows > 0 else 0
    coverage_ratio = round(covered_series / max(expected_series, 1), 5)

    # 5. Reviewable Retraining Trigger Policy (NEVER auto-promotes!)
    trigger_reasons: list[str] = []
    if overall_feature_drift_status == "SIGNIFICANT_DRIFT":
        trigger_reasons.append(f"Feature PSI={max_psi:.3f} >= 0.25 on {drifted_features}")
    if demand_shifted:
        trigger_reasons.append("Significant demand distribution shift detected")
    if perf_degraded:
        trigger_reasons.append("Realized forecast accuracy or directional bias breached threshold")
    if model_age_days > 30.0:
        trigger_reasons.append(f"Model age ({model_age_days}d) exceeds 30-day review cadence")

    retraining_policy = {
        "policy_status": "RETRAIN_CANDIDATE_TRIGGERED" if trigger_reasons else "NO_RETRAIN_REQUIRED",
        "trigger_reasons": trigger_reasons,
        "auto_promote_allowed": False,
        "governance_rule": (
            "Retraining triggers register a challenger training job only. Candidate models can NEVER "
            "be auto-promoted; they must pass validation accuracy + directional bias quality gates and "
            "receive explicit Model Reviewer / Administrator approval."
        ),
    }

    return {
        "evaluated_at_utc": now_dt.isoformat(),
        "active_model_version": active_model_meta.get("model_version", "unknown"),
        "active_model_name": active_model_meta.get("model_name", "unknown"),
        "model_age_days": model_age_days,
        "data_quality_health": {
            "completeness_ratio": dq_report.get("data_completeness_ratio", 1.0),
            "missing_or_imputed_price_rate": dq_report.get("price_imputed_rate", 0.0),
            "duplicate_record_rate": dq_report.get("duplicate_rate", 0.0),
            "quarantined_rows_total": dq_report.get("quarantined_rows_total", 0),
        },
        "operational_inference_health": {
            "expected_active_series": expected_series,
            "predicted_series_count": covered_series,
            "prediction_coverage_ratio": coverage_ratio,
            "last_batch_total_duration_ms": b_stats.get("total_batch_ms", 0.0),
            "last_batch_model_execution_ms": b_stats.get("model_execution_ms", 0.0),
            "failed_inference_jobs_count": b_stats.get("failed_jobs_count", 0),
        },
        "feature_drift": {
            "overall_status": overall_feature_drift_status,
            "max_feature_psi": max_psi,
            "drifted_features": drifted_features,
            "features": feature_drift_details,
        },
        "demand_drift": demand_drift,
        "performance_monitoring": performance_monitoring,
        "retraining_policy": retraining_policy,
    }
