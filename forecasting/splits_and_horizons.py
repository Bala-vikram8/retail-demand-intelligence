"""
Chronological Splitting, Frozen Test Hashing, and Forecast-Origin-Safe Multi-Horizon Dataset Builder.

Explicitly distinguishes:
1. Rolling 1-day-ahead evaluation (`rolling_1d`): forecast origin steps forward 1 day at a time (h = 1).
2. Fixed-origin multi-day forecasting (`fixed_origin_multiday`, h = 1..28 with milestone evaluations at h in {1, 7, 14, 28}):
   - Historical features (HISTORICAL_OBSERVED_AT_ORIGIN) are frozen strictly at forecast origin `t_0`.
   - Known-future covariates (KNOWN_FUTURE_AT_ORIGIN) come from target date `t_0 + h`.
   - If `future_promo_known_at_origin=False`, `known_promo_flag` for `h > 0` is masked to `0` (used in Failure Experiment #6).
   - Zero actual sales observations from `t > t_0` are EVER accessible when predicting `[t_0 + 1, t_0 + H]`.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import pandas as pd

from features.gold_features import FEATURE_AVAILABILITY_CONTRACT

STATIC_COLS = [c for c, kind in FEATURE_AVAILABILITY_CONTRACT.items() if kind == "STATIC_ENTITY_METADATA"]
KNOWN_FUTURE_COLS = [c for c, kind in FEATURE_AVAILABILITY_CONTRACT.items() if kind == "KNOWN_FUTURE_AT_ORIGIN"]
HISTORICAL_ORIGIN_COLS = [
    c for c, kind in FEATURE_AVAILABILITY_CONTRACT.items() if kind == "HISTORICAL_OBSERVED_AT_ORIGIN"
]

DIRECT_HORIZON_FEATURES: list[str] = STATIC_COLS + HISTORICAL_ORIGIN_COLS + KNOWN_FUTURE_COLS + ["horizon_days"]


@dataclass(frozen=True)
class ChronologicalSplitPlan:
    all_dates: list[str]
    rolling_val_origins: list[str]
    primary_val_origin: str
    frozen_test_origin: str
    frozen_test_start_date: str
    frozen_test_end_date: str
    horizon_max: int
    frozen_test_sha256: str


def compute_dataframe_sha256(df: pd.DataFrame, cols: list[str] | None = None) -> str:
    use_cols = cols or sorted(df.columns.tolist())
    ordered = df[use_cols].sort_values(use_cols[: min(3, len(use_cols))]).reset_index(drop=True)
    csv_bytes = ordered.to_csv(index=False, float_format="%.6f").encode("utf-8")
    return hashlib.sha256(csv_bytes).hexdigest()


def build_chronological_split_plan(
    gold_df: pd.DataFrame,
    horizon_max: int = 28,
    n_rolling_val_origins: int = 3,
) -> ChronologicalSplitPlan:
    df = gold_df.copy()
    df["event_date_str"] = pd.to_datetime(df["event_date"]).dt.strftime("%Y-%m-%d")
    unique_dates = sorted(df["event_date_str"].unique().tolist())

    min_required = horizon_max * (n_rolling_val_origins + 2) + 56
    if len(unique_dates) < min_required:
        raise ValueError(
            f"Insufficient chronological dates ({len(unique_dates)}) for {n_rolling_val_origins} rolling origins + test of {horizon_max}d."
        )

    # Final `horizon_max` days = untouched frozen test window [t_test_start .. t_max]
    # Origin for frozen test = day immediately preceding frozen test start (`unique_dates[-horizon_max - 1]`)
    test_origin_idx = len(unique_dates) - horizon_max - 1
    frozen_test_origin = unique_dates[test_origin_idx]
    frozen_test_start = unique_dates[test_origin_idx + 1]
    frozen_test_end = unique_dates[-1]

    rolling_val_origins: list[str] = []
    for k in range(n_rolling_val_origins, 0, -1):
        orig_idx = test_origin_idx - k * horizon_max
        rolling_val_origins.append(unique_dates[orig_idx])

    primary_val_origin = rolling_val_origins[-1]

    frozen_test_slice = df[
        (df["event_date_str"] >= frozen_test_start) & (df["event_date_str"] <= frozen_test_end)
    ]
    frozen_hash = compute_dataframe_sha256(
        frozen_test_slice,
        cols=["series_id", "event_date_str", "sales_qty", "sell_price"],
    )

    return ChronologicalSplitPlan(
        all_dates=unique_dates,
        rolling_val_origins=rolling_val_origins,
        primary_val_origin=primary_val_origin,
        frozen_test_origin=frozen_test_origin,
        frozen_test_start_date=frozen_test_start,
        frozen_test_end_date=frozen_test_end,
        horizon_max=horizon_max,
        frozen_test_sha256=frozen_hash,
    )


def build_fixed_origin_eval_frame(
    gold_df: pd.DataFrame,
    origin_date: str,
    horizons: list[int] | None = None,
    future_promo_known_at_origin: bool = True,
) -> pd.DataFrame:
    """
    Constructs a strictly leak-free evaluation dataset from a single fixed forecast origin `origin_date`.
    - Historical state features are frozen from row `(series_id, origin_date)` (where lag_1 = y_{t_0 - 1},
      and we ALSO bind `origin_sales_t0 = y_{t_0}` into shifted origin state by shifting origin by +1 day,
      OR even cleaner: using row `t_0 + 1`'s Gold historical features ONLY for `h=1`, while for `h >= 1`
      taking row `t_0 + 1`'s historical features — which use strictly `t <= t_0` observations!).
    WAIT — verify that!
    In Gold (`build_gold_features_spark`):
    For row `d = t_0 + 1`:
      - `lag_1` = `sales_qty` at `t_0`!
      - `lag_7` = `sales_qty` at `t_0 - 6`!
      - `rolling_mean_7` = average of `sales_qty` over `[t_0 - 6 .. t_0]`!
      - `rolling_mean_28` = average of `sales_qty` over `[t_0 - 27 .. t_0]`!
      - `days_since_last_sale`, `adi_trailing_56`, `lag_price_1` = all computed strictly from `t <= t_0`!
    Therefore, freezing the `HISTORICAL_ORIGIN_COLS` from row `t_0 + 1` captures 100% of information up to and
    including `t_0`, and ZERO information from `t >= t_0 + 1`!
    """
    df = gold_df.copy()
    df["event_date_str"] = pd.to_datetime(df["event_date"]).dt.strftime("%Y-%m-%d")
    unique_dates = sorted(df["event_date_str"].unique().tolist())
    if origin_date not in unique_dates:
        raise ValueError(f"Origin date {origin_date} not found in Gold table dates.")

    orig_idx = unique_dates.index(origin_date)
    max_avail_h = len(unique_dates) - 1 - orig_idx
    use_horizons = [h for h in (horizons or list(range(1, 29))) if 1 <= h <= max_avail_h]
    if not use_horizons:
        raise ValueError(f"No future target dates available after origin_date={origin_date}.")

    first_step_date = unique_dates[orig_idx + 1]
    origin_state = df[df["event_date_str"] == first_step_date][
        ["series_id", "item_id", "dept_id", "cat_id", "store_id", "state_id"] + STATIC_COLS + HISTORICAL_ORIGIN_COLS
    ].copy()

    target_date_map = {unique_dates[orig_idx + h]: h for h in use_horizons}
    future_rows = df[df["event_date_str"].isin(set(target_date_map.keys()))][
        ["series_id", "event_date_str", "sales_qty"] + KNOWN_FUTURE_COLS
    ].copy()
    future_rows["horizon_days"] = future_rows["event_date_str"].map(target_date_map).astype(int)

    if not future_promo_known_at_origin:
        future_rows["known_promo_flag"] = 0

    merged = future_rows.merge(origin_state, on="series_id", how="inner")
    merged = merged.rename(columns={"event_date_str": "target_date", "sales_qty": "actual_sales"})
    merged["forecast_origin"] = origin_date
    return merged.sort_values(["series_id", "horizon_days"]).reset_index(drop=True)


def build_direct_multihorizon_training_frame(
    gold_df: pd.DataFrame,
    cutoff_date_inclusive: str,
    sampled_horizons: list[int] | None = None,
    origin_stride: int = 3,
    future_promo_known_at_origin: bool = True,
) -> pd.DataFrame:
    """
    Builds a multi-horizon direct supervised training set strictly from observations `<= cutoff_date_inclusive`.
    Both every forecast origin `t_0` AND every target date `t_0 + h` satisfy `t_0 + h <= cutoff_date_inclusive`,
    guaranteeing zero validation or test data leakage.
    """
    df = gold_df.copy()
    df["event_date_str"] = pd.to_datetime(df["event_date"]).dt.strftime("%Y-%m-%d")
    eligible = df[df["event_date_str"] <= cutoff_date_inclusive].copy()
    dates = sorted(eligible["event_date_str"].unique().tolist())

    horizons = sampled_horizons or [1, 2, 3, 5, 7, 10, 14, 21, 28]
    max_h = max(horizons)
    if len(dates) <= max_h + 5:
        horizons = [h for h in horizons if h < len(dates) - 2]
        max_h = max(horizons)

    # Index by (series_id, date_idx) via vectorized shift across sorted panel
    eligible = eligible.sort_values(["series_id", "event_date_str"]).reset_index(drop=True)
    date_to_idx = {d: i for i, d in enumerate(dates)}
    eligible["_d_idx"] = eligible["event_date_str"].map(date_to_idx)

    # Select origin first-step indices strided across history to capture full seasonal cycle cleanly and fast
    valid_first_step_indices = set(range(0, len(dates) - max_h, origin_stride))
    # Always include the most recent 14 origins prior to cutoff so recent trend regime is well represented
    for recent_idx in range(max(0, len(dates) - max_h - 14), len(dates) - max_h):
        valid_first_step_indices.add(recent_idx)

    base_states = eligible[eligible["_d_idx"].isin(valid_first_step_indices)][
        ["series_id", "_d_idx"] + STATIC_COLS + HISTORICAL_ORIGIN_COLS
    ].copy()

    target_lookup = eligible[["series_id", "_d_idx", "event_date_str", "sales_qty"] + KNOWN_FUTURE_COLS].copy()

    frames: list[pd.DataFrame] = []
    for h in horizons:
        st = base_states.copy()
        st["_target_idx"] = st["_d_idx"] + (h - 1)
        joined = st.merge(
            target_lookup,
            left_on=["series_id", "_target_idx"],
            right_on=["series_id", "_d_idx"],
            how="inner",
            suffixes=("", "_tgt"),
        )
        joined["horizon_days"] = int(h)
        if not future_promo_known_at_origin:
            joined["known_promo_flag"] = 0
        frames.append(joined[["series_id", "event_date_str", "sales_qty", "horizon_days"] + STATIC_COLS + HISTORICAL_ORIGIN_COLS + KNOWN_FUTURE_COLS])

    train_multi = pd.concat(frames, ignore_index=True)
    return train_multi.rename(columns={"event_date_str": "target_date", "sales_qty": "actual_sales"})


def build_rolling_1d_eval_frame(
    gold_df: pd.DataFrame,
    start_date_inclusive: str,
    end_date_inclusive: str,
) -> pd.DataFrame:
    """
    Builds a rolling 1-day-ahead evaluation frame (`h = 1`) where the forecast origin updates daily (`t - 1 -> t`).
    Explicitly labeled `eval_regime = 'rolling_1d'` so it is never conflated with fixed-origin 28-day forecasts.
    """
    df = gold_df.copy()
    df["event_date_str"] = pd.to_datetime(df["event_date"]).dt.strftime("%Y-%m-%d")
    sub = df[(df["event_date_str"] >= start_date_inclusive) & (df["event_date_str"] <= end_date_inclusive)].copy()
    sub["horizon_days"] = 1
    sub["forecast_origin"] = (pd.to_datetime(sub["event_date_str"]) - pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d")
    return sub.rename(columns={"event_date_str": "target_date", "sales_qty": "actual_sales"}).reset_index(drop=True)
