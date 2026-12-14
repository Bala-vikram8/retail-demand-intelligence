"""
Statistical Baseline Forecasting Models.

Implemented baselines (all receiving identical historical cutoff `<= origin_date` and horizons `h = 1..28`):
1. SeasonalNaive7d: Repeats the most recent observation from the matching day-of-week at or before origin `t_0`.
2. MovingAverage28d: Trailing 28-day mean observed up through `t_0` (handles missing/short series gracefully).
3. ExponentialSmoothingETS: Per-series Holt-Winters additive weekly seasonal Exponential Smoothing (`seasonal_periods=7`)
   for regular demand series (`ADI < 2.0`), with automatic fallback to `SimpleExpSmoothing` level smoothing for
   sparse intermittent series (`ADI >= 2.0`) where 7 seasonal states would over-parameterize zero runs.
"""

from __future__ import annotations

import time
import warnings
from typing import Any

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing, SimpleExpSmoothing


def _extract_history_panel(gold_df: pd.DataFrame, origin_date: str) -> pd.DataFrame:
    df = gold_df.copy()
    df["event_date_str"] = pd.to_datetime(df["event_date"]).dt.strftime("%Y-%m-%d")
    return (
        df[df["event_date_str"] <= origin_date][["series_id", "event_date_str", "sales_qty"]]
        .sort_values(["series_id", "event_date_str"])
        .reset_index(drop=True)
    )


class SeasonalNaive7dForecaster:
    model_name = "SeasonalNaive_7d"
    model_family = "statistical_baseline"

    def predict_fixed_origin(
        self,
        gold_df: pd.DataFrame,
        eval_frame: pd.DataFrame,
        origin_date: str,
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        t0 = time.perf_counter()
        hist = _extract_history_panel(gold_df, origin_date)

        # Map each series to its last 7 observed sales [y_{t0-6}, ..., y_{t0}] and residual scale
        lookup_cycle: dict[str, np.ndarray] = {}
        resid_q80: dict[str, float] = {}
        for sid, grp in hist.groupby("series_id", sort=False):
            y = grp["sales_qty"].to_numpy(dtype=np.float64)
            if len(y) >= 7:
                last7 = y[-7:]
                diffs = np.abs(y[7:] - y[:-7]) if len(y) > 7 else np.abs(y - np.mean(y))
            else:
                pad = np.full(7, float(np.mean(y)) if len(y) else 0.0)
                pad[-len(y) :] = y
                last7 = pad
                diffs = np.abs(y - np.mean(y)) if len(y) else np.array([1.0])
            lookup_cycle[str(sid)] = last7
            resid_q80[str(sid)] = float(np.quantile(diffs, 0.80)) if len(diffs) > 0 else 1.0

        out = eval_frame.copy()
        preds = np.zeros(len(out), dtype=np.float64)
        lo = np.zeros(len(out), dtype=np.float64)
        hi = np.zeros(len(out), dtype=np.float64)

        sids = out["series_id"].astype(str).to_numpy()
        hs = out["horizon_days"].to_numpy(dtype=int)
        for i in range(len(out)):
            cyc = lookup_cycle.get(sids[i])
            if cyc is None:
                continue
            # cyc[-1] is t_0 (h=7,14,21,28); cyc[0] is t_0 - 6 (h=1,8,15,22)
            idx = (hs[i] - 1) % 7
            p = max(0.0, float(cyc[idx]))
            w = resid_q80.get(sids[i], 1.0) * np.sqrt(1.0 + 0.1 * ((hs[i] - 1) // 7))
            preds[i] = p
            lo[i] = max(0.0, p - w)
            hi[i] = p + w

        out["point_forecast"] = preds
        out["lower_p10"] = lo
        out["upper_p90"] = hi
        elapsed = round(time.perf_counter() - t0, 4)
        return out, {"train_and_predict_seconds": elapsed, "hyperparameters": {"seasonal_period": 7}}

    def predict_rolling_1d(self, rolling_frame: pd.DataFrame) -> pd.DataFrame:
        out = rolling_frame.copy()
        p = np.maximum(out["lag_7"].fillna(out["lag_1"]).fillna(0.0).to_numpy(dtype=np.float64), 0.0)
        s = out["rolling_std_28"].fillna(1.0).to_numpy(dtype=np.float64)
        out["point_forecast"] = p
        out["lower_p10"] = np.maximum(0.0, p - 1.28 * s)
        out["upper_p90"] = p + 1.28 * s
        return out


class MovingAverage28dForecaster:
    model_name = "MovingAverage_28d"
    model_family = "statistical_baseline"

    def __init__(self, window: int = 28) -> None:
        self.window = window

    def predict_fixed_origin(
        self,
        gold_df: pd.DataFrame,
        eval_frame: pd.DataFrame,
        origin_date: str,
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        t0 = time.perf_counter()
        hist = _extract_history_panel(gold_df, origin_date)

        mean_map: dict[str, float] = {}
        std_map: dict[str, float] = {}
        for sid, grp in hist.groupby("series_id", sort=False):
            y = grp["sales_qty"].to_numpy(dtype=np.float64)
            tail = y[-self.window :] if len(y) >= 1 else np.array([0.0])
            mean_map[str(sid)] = max(0.0, float(np.mean(tail)))
            std_map[str(sid)] = float(np.std(tail)) if len(tail) > 1 else 0.5

        out = eval_frame.copy()
        p = out["series_id"].astype(str).map(mean_map).fillna(0.0).to_numpy(dtype=np.float64)
        s = out["series_id"].astype(str).map(std_map).fillna(0.5).to_numpy(dtype=np.float64)
        out["point_forecast"] = p
        out["lower_p10"] = np.maximum(0.0, p - 1.28 * s)
        out["upper_p90"] = p + 1.28 * s
        elapsed = round(time.perf_counter() - t0, 4)
        return out, {"train_and_predict_seconds": elapsed, "hyperparameters": {"window_days": self.window}}

    def predict_rolling_1d(self, rolling_frame: pd.DataFrame) -> pd.DataFrame:
        out = rolling_frame.copy()
        p = np.maximum(out["rolling_mean_28"].fillna(0.0).to_numpy(dtype=np.float64), 0.0)
        s = out["rolling_std_28"].fillna(0.5).to_numpy(dtype=np.float64)
        out["point_forecast"] = p
        out["lower_p10"] = np.maximum(0.0, p - 1.28 * s)
        out["upper_p90"] = p + 1.28 * s
        return out


class ExponentialSmoothingETSForecaster:
    """
    Holt-Winters Additive Seasonal Exponential Smoothing (period=7, max trailing 182 days for local regime fidelity)
    with SimpleExpSmoothing fallback for highly intermittent series (`ADI >= 2.0` or `< 21` observations).
    """

    model_name = "ExponentialSmoothing_ETS"
    model_family = "statistical_baseline"

    def __init__(self, max_history_days: int = 182) -> None:
        self.max_history_days = max_history_days

    def predict_fixed_origin(
        self,
        gold_df: pd.DataFrame,
        eval_frame: pd.DataFrame,
        origin_date: str,
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        t0 = time.perf_counter()
        hist = _extract_history_panel(gold_df, origin_date)
        max_h = int(eval_frame["horizon_days"].max())

        forecast_lookup: dict[tuple[str, int], tuple[float, float, float]] = {}
        seasonal_fits = 0
        ses_fallbacks = 0

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for sid, grp in hist.groupby("series_id", sort=False):
                y_full = grp["sales_qty"].to_numpy(dtype=np.float64)
                y = y_full[-self.max_history_days :] if len(y_full) > self.max_history_days else y_full
                nz_count = int(np.sum(y > 0))
                adi = len(y) / max(nz_count, 1)

                try:
                    if len(y) >= 28 and adi < 2.0 and np.std(y) > 1e-6:
                        fit = ExponentialSmoothing(
                            y,
                            trend=None,
                            seasonal="add",
                            seasonal_periods=7,
                            initialization_method="estimated",
                        ).fit(optimized=True)
                        fc = np.maximum(0.0, np.asarray(fit.forecast(max_h), dtype=np.float64))
                        resid_std = float(np.std(y - fit.fittedvalues))
                        seasonal_fits += 1
                    else:
                        fit = SimpleExpSmoothing(y, initialization_method="heuristic").fit(optimized=True)
                        fc = np.maximum(0.0, np.asarray(fit.forecast(max_h), dtype=np.float64))
                        resid_std = float(np.std(y - fit.fittedvalues))
                        ses_fallbacks += 1
                except Exception:
                    fc = np.full(max_h, max(0.0, float(np.mean(y[-28:])) if len(y) else 0.0))
                    resid_std = float(np.std(y[-28:])) if len(y) > 1 else 0.5
                    ses_fallbacks += 1

                if not np.all(np.isfinite(fc)):
                    fc = np.full(max_h, max(0.0, float(np.mean(y[-28:])) if len(y) else 0.0))

                for h in range(1, max_h + 1):
                    p = float(fc[h - 1])
                    spread = 1.28 * resid_std * np.sqrt(1.0 + 0.05 * (h - 1))
                    forecast_lookup[(str(sid), h)] = (p, max(0.0, p - spread), p + spread)

        out = eval_frame.copy()
        sids = out["series_id"].astype(str).to_numpy()
        hs = out["horizon_days"].to_numpy(dtype=int)
        p_arr = np.zeros(len(out), dtype=np.float64)
        lo_arr = np.zeros(len(out), dtype=np.float64)
        hi_arr = np.zeros(len(out), dtype=np.float64)

        for i in range(len(out)):
            p, lo, hi = forecast_lookup.get((sids[i], int(hs[i])), (0.0, 0.0, 0.5))
            p_arr[i] = p
            lo_arr[i] = lo
            hi_arr[i] = hi

        out["point_forecast"] = p_arr
        out["lower_p10"] = lo_arr
        out["upper_p90"] = hi_arr
        elapsed = round(time.perf_counter() - t0, 4)
        return out, {
            "train_and_predict_seconds": elapsed,
            "hyperparameters": {
                "seasonal_periods": 7,
                "seasonal": "add",
                "intermittent_adi_fallback_threshold": 2.0,
                "max_history_days": self.max_history_days,
                "seasonal_series_count": seasonal_fits,
                "ses_intermittent_fallback_count": ses_fallbacks,
            },
        }
