"""
Retail Forecasting Metrics, Segmented Diagnostics, and Moving-Block Bootstrap Uncertainty.

Mathematical Definitions (zero-denominator safe, ratio-of-sums WAPE & Bias):
- MAE = (1 / N) * sum(|y_i - y_hat_i|)
- RMSE = sqrt((1 / N) * sum((y_i - y_hat_i)^2))
- WAPE = sum(|y_i - y_hat_i|) / sum(|y_i|)   [None if sum(|y_i|) == 0; NEVER mean of item MAPEs]
- Signed Bias = sum(y_hat_i - y_i) / sum(y_i) [Positive = overforecast, Negative = underforecast]
- MASE = mean_s( MAE_s / Scale_MAE_7d_in_sample_s ) across series with Scale_MAE_7d_in_sample_s > 0
- RMSSE = mean_s( sqrt( MSE_s / Scale_MSE_1d_in_sample_s ) ) across series with Scale_MSE_1d_in_sample_s > 0
- PICP_80 = (1 / N) * sum( 1[lower_p10_i <= y_i <= upper_p90_i] )
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def compute_in_sample_series_scales(
    train_df: pd.DataFrame,
    series_col: str = "series_id",
    date_col: str = "event_date",
    target_col: str = "sales_qty",
    seasonal_period: int = 7,
) -> dict[str, dict[str, float]]:
    """
    Precomputes per-series in-sample naive denominators exclusively from training data
    for MASE (seasonal period m=7) and M5-style RMSSE (first-difference scale).
    """
    ordered = train_df.sort_values([series_col, date_col])
    scales: dict[str, dict[str, float]] = {}
    for sid, grp in ordered.groupby(series_col, sort=False):
        y = grp[target_col].to_numpy(dtype=np.float64)
        # M5 convention: compute scale starting from first non-zero active period
        nz_idx = np.flatnonzero(y > 0)
        y_active = y[nz_idx[0] :] if len(nz_idx) > 0 else y

        if len(y_active) > seasonal_period:
            mase_denom = float(np.mean(np.abs(y_active[seasonal_period:] - y_active[:-seasonal_period])))
        elif len(y_active) > 1:
            mase_denom = float(np.mean(np.abs(np.diff(y_active))))
        else:
            mase_denom = 0.0

        if len(y_active) > 1:
            rmsse_denom = float(np.mean(np.square(np.diff(y_active))))
        else:
            rmsse_denom = 0.0

        scales[str(sid)] = {
            "mase_denom": mase_denom,
            "rmsse_denom": rmsse_denom,
            "train_mean_demand": float(np.mean(y)),
            "train_total_demand": float(np.sum(y)),
        }
    return scales


def compute_core_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    lower_p10: np.ndarray | None = None,
    upper_p90: np.ndarray | None = None,
    series_ids: np.ndarray | None = None,
    series_scales: dict[str, dict[str, float]] | None = None,
) -> dict[str, Any]:
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.maximum(np.asarray(y_pred, dtype=np.float64), 0.0)
    n = int(len(y_t))
    if n == 0:
        return {
            "count": 0,
            "mae": None,
            "rmse": None,
            "wape": None,
            "signed_bias": None,
            "mase": None,
            "rmsse": None,
            "picp_80": None,
            "zero_denominator": True,
        }

    err = y_p - y_t
    abs_err = np.abs(err)
    sq_err = np.square(err)

    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean(sq_err)))
    denom = float(np.sum(np.abs(y_t)))
    signed_denom = float(np.sum(y_t))

    zero_denom = denom <= 1e-12
    wape = None if zero_denom else float(np.sum(abs_err) / denom)
    signed_bias = None if signed_denom <= 1e-12 else float(np.sum(err) / signed_denom)

    picp_80: float | None = None
    mean_interval_width: float | None = None
    if lower_p10 is not None and upper_p90 is not None:
        lo = np.maximum(np.asarray(lower_p10, dtype=np.float64), 0.0)
        hi = np.maximum(np.asarray(upper_p90, dtype=np.float64), lo)
        covered = (y_t >= lo) & (y_t <= hi)
        picp_80 = float(np.mean(covered))
        mean_interval_width = float(np.mean(hi - lo))

    mase_val: float | None = None
    rmsse_val: float | None = None
    scaled_series_evaluated = 0

    if series_ids is not None and series_scales:
        df_tmp = pd.DataFrame({"sid": series_ids, "ae": abs_err, "se": sq_err})
        mase_list: list[float] = []
        rmsse_list: list[float] = []
        for sid, grp in df_tmp.groupby("sid", sort=False):
            sc = series_scales.get(str(sid))
            if not sc:
                continue
            if sc["mase_denom"] > 1e-9:
                mase_list.append(float(grp["ae"].mean()) / sc["mase_denom"])
            if sc["rmsse_denom"] > 1e-9:
                rmsse_list.append(float(np.sqrt(float(grp["se"].mean()) / sc["rmsse_denom"])))
        if mase_list:
            mase_val = float(np.mean(mase_list))
            scaled_series_evaluated = len(mase_list)
        if rmsse_list:
            rmsse_val = float(np.mean(rmsse_list))

    return {
        "count": n,
        "total_actual_units": round(signed_denom, 4),
        "total_predicted_units": round(float(np.sum(y_p)), 4),
        "mae": round(mae, 5),
        "rmse": round(rmse, 5),
        "wape": round(wape, 5) if wape is not None else None,
        "signed_bias": round(signed_bias, 5) if signed_bias is not None else None,
        "mase": round(mase_val, 5) if mase_val is not None else None,
        "rmsse": round(rmsse_val, 5) if rmsse_val is not None else None,
        "scaled_series_evaluated": scaled_series_evaluated,
        "picp_80": round(picp_80, 5) if picp_80 is not None else None,
        "mean_interval_width_80": round(mean_interval_width, 5) if mean_interval_width is not None else None,
        "zero_denominator": zero_denom,
    }


def moving_block_bootstrap_ci(
    eval_df: pd.DataFrame,
    y_true_col: str = "actual_sales",
    y_pred_col: str = "point_forecast",
    date_col: str = "target_date",
    block_length_days: int = 7,
    n_boot: int = 200,
    seed: int = 42,
) -> dict[str, dict[str, float | None]]:
    """
    Grouped calendar moving-block bootstrap across contiguous 7-day blocks.
    Preserves both cross-series contemporaneous correlation and intra-week serial correlation.
    """
    rng = np.random.default_rng(seed)
    by_date = (
        eval_df.groupby(date_col, sort=True)
        .apply(
            lambda g: pd.Series(
                {
                    "n": len(g),
                    "sum_y": float(g[y_true_col].sum()),
                    "sum_err": float((np.maximum(g[y_pred_col], 0.0) - g[y_true_col]).sum()),
                    "sum_ae": float(np.abs(np.maximum(g[y_pred_col], 0.0) - g[y_true_col]).sum()),
                    "sum_se": float(np.square(np.maximum(g[y_pred_col], 0.0) - g[y_true_col]).sum()),
                }
            ),
            include_groups=False,
        )
        .reset_index()
    )

    t_len = len(by_date)
    if t_len == 0:
        return {}

    blk = min(block_length_days, t_len)
    n_blocks = int(np.ceil(t_len / blk))
    max_start = max(1, t_len - blk + 1)

    n_arr = by_date["n"].to_numpy(dtype=np.float64)
    y_arr = by_date["sum_y"].to_numpy(dtype=np.float64)
    err_arr = by_date["sum_err"].to_numpy(dtype=np.float64)
    ae_arr = by_date["sum_ae"].to_numpy(dtype=np.float64)
    se_arr = by_date["sum_se"].to_numpy(dtype=np.float64)

    wape_samples: list[float] = []
    bias_samples: list[float] = []
    mae_samples: list[float] = []
    rmse_samples: list[float] = []

    for _ in range(n_boot):
        starts = rng.integers(0, max_start, size=n_blocks)
        idx = np.concatenate([np.arange(s, s + blk) for s in starts])[:t_len]
        tot_n = float(np.sum(n_arr[idx]))
        tot_y = float(np.sum(y_arr[idx]))
        tot_ae = float(np.sum(ae_arr[idx]))
        tot_se = float(np.sum(se_arr[idx]))
        tot_err = float(np.sum(err_arr[idx]))

        if tot_n > 0:
            mae_samples.append(tot_ae / tot_n)
            rmse_samples.append(float(np.sqrt(tot_se / tot_n)))
        if tot_y > 1e-12:
            wape_samples.append(tot_ae / tot_y)
            bias_samples.append(tot_err / tot_y)

    def _ci(arr: list[float]) -> dict[str, float | None]:
        if not arr:
            return {"p025": None, "p500": None, "p975": None}
        q = np.quantile(arr, [0.025, 0.5, 0.975])
        return {"p025": round(float(q[0]), 5), "p500": round(float(q[1]), 5), "p975": round(float(q[2]), 5)}

    return {
        "wape_ci95": _ci(wape_samples),
        "signed_bias_ci95": _ci(bias_samples),
        "mae_ci95": _ci(mae_samples),
        "rmse_ci95": _ci(rmse_samples),
    }


def compute_segmented_metrics(
    eval_df: pd.DataFrame,
    series_scales: dict[str, dict[str, float]] | None = None,
) -> dict[str, Any]:
    """
    Computes segmented accuracy & directional bias across all required operational dimensions:
    1. Milestone Forecast Horizons (h in {1, 7, 14, 28}) + Horizon Buckets (1-7, 8-14, 15-21, 22-28)
    2. Product Category (FOODS, HOUSEHOLD, HOBBIES)
    3. Store Identifier (CA_1..4, TX_1..3, WI_1..3)
    4. Demand Volume Quartile (Q1_Tail, Q2_ModLow, Q3_ModHigh, Q4_HighVelocity)
    5. Promotional Activity (Promo_Active vs Non_Promo)
    6. Intermittent Demand Regime (Intermittent_ADI_ge_1.32 vs Smooth_ADI_lt_1.32)
    """
    df = eval_df.copy()

    if series_scales:
        vol_map = {sid: v["train_mean_demand"] for sid, v in series_scales.items()}
        df["_train_vol"] = df["series_id"].map(vol_map).fillna(0.0)
    else:
        df["_train_vol"] = df.groupby("series_id")["actual_sales"].transform("mean")

    try:
        df["volume_tier"] = pd.qcut(
            df["_train_vol"].rank(method="first"),
            q=4,
            labels=["Q1_Low_Tail", "Q2_Moderate_Low", "Q3_Moderate_High", "Q4_High_Velocity"],
        ).astype(str)
    except ValueError:
        df["volume_tier"] = "All_Volume"

    def _slice_metrics(sub: pd.DataFrame) -> dict[str, Any]:
        lo = sub["lower_p10"].to_numpy() if "lower_p10" in sub.columns and sub["lower_p10"].notna().all() else None
        hi = sub["upper_p90"].to_numpy() if "upper_p90" in sub.columns and sub["upper_p90"].notna().all() else None
        return compute_core_metrics(
            y_true=sub["actual_sales"].to_numpy(),
            y_pred=sub["point_forecast"].to_numpy(),
            lower_p10=lo,
            upper_p90=hi,
            series_ids=sub["series_id"].to_numpy(),
            series_scales=series_scales,
        )

    by_milestone_horizon: dict[str, Any] = {}
    for h in (1, 7, 14, 28):
        sub_h = df[df["horizon_days"] == h]
        if not sub_h.empty:
            by_milestone_horizon[f"h_{h}"] = _slice_metrics(sub_h)

    by_horizon_bucket: dict[str, Any] = {}
    for label, lo_h, hi_h in [("days_1_7", 1, 7), ("days_8_14", 8, 14), ("days_15_21", 15, 21), ("days_22_28", 22, 28)]:
        sub_b = df[(df["horizon_days"] >= lo_h) & (df["horizon_days"] <= hi_h)]
        if not sub_b.empty:
            by_horizon_bucket[label] = _slice_metrics(sub_b)

    by_category = {str(k): _slice_metrics(g) for k, g in df.groupby("cat_id", sort=True)}
    by_store = {str(k): _slice_metrics(g) for k, g in df.groupby("store_id", sort=True)}
    by_volume = {str(k): _slice_metrics(g) for k, g in df.groupby("volume_tier", sort=True)}

    promo_flag = ((df.get("known_promo_flag", 0) == 1) | (df.get("snap_active", 0) == 1) | (df.get("is_holiday_event", 0) == 1)).astype(int)
    df["_promo_segment"] = np.where(promo_flag == 1, "promo_or_event_active", "baseline_non_promo")
    by_promotion = {str(k): _slice_metrics(g) for k, g in df.groupby("_promo_segment", sort=True)}

    inter_col = df["is_intermittent_series"] if "is_intermittent_series" in df.columns else 0
    df["_intermittent_segment"] = np.where(inter_col == 1, "intermittent_adi_ge_1.32", "smooth_adi_lt_1.32")
    by_intermittency = {str(k): _slice_metrics(g) for k, g in df.groupby("_intermittent_segment", sort=True)}

    return {
        "by_milestone_horizon": by_milestone_horizon,
        "by_horizon_week_bucket": by_horizon_bucket,
        "by_category": by_category,
        "by_store": by_store,
        "by_demand_volume_tier": by_volume,
        "by_promotion_activity": by_promotion,
        "by_intermittency_regime": by_intermittency,
    }
