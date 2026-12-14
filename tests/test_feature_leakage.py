"""
Anti-Leakage, Historical Shift Alignment, Known-Future Covariate, and Chronological Split Tests.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from features.gold_features import MODEL_FEATURE_COLUMNS, build_gold_features_spark
from forecasting.splits_and_horizons import (
    HISTORICAL_ORIGIN_COLS,
    build_chronological_split_plan,
    build_direct_multihorizon_training_frame,
    build_fixed_origin_eval_frame,
)


def test_future_target_mutation_invariance(ci_medallion_bundle, spark_session) -> None:
    """
    Gold anti-leakage proof: mutating sales_qty for dates strictly after cutoff `t_0` by +50,000 units
    must produce ZERO change across every Gold feature column for dates `<= t_0`.
    """
    from pyspark.sql import functions as F

    lh = ci_medallion_bundle["lakehouse_root"]
    silver_sdf = spark_session.read.format("delta").load(str(lh / "silver" / "retail_panel"))
    one_series_id = silver_sdf.select("series_id").first()["series_id"]

    sdf_orig = silver_sdf.filter(F.col("series_id") == one_series_id)
    dates_sorted = [
        str(r["d"])
        for r in sdf_orig.select(F.date_format("event_date", "yyyy-MM-dd").alias("d")).orderBy("d").collect()
    ]
    cutoff_date = dates_sorted[len(dates_sorted) // 2]

    is_future = F.date_format("event_date", "yyyy-MM-dd") > F.lit(cutoff_date)
    sdf_mut = sdf_orig.withColumn(
        "sales_qty",
        F.when(is_future, F.col("sales_qty") + F.lit(50000.0)).otherwise(F.col("sales_qty")),
    ).withColumn(
        "sell_price",
        F.when(is_future, F.col("sell_price") + F.lit(999.0)).otherwise(F.col("sell_price")),
    )

    out_dir_1 = lh / "_tmp_leak_1"
    out_dir_2 = lh / "_tmp_leak_2"
    build_gold_features_spark(sdf_orig).write.mode("overwrite").parquet(str(out_dir_1))
    build_gold_features_spark(sdf_mut).write.mode("overwrite").parquet(str(out_dir_2))

    g_orig = pd.read_parquet(out_dir_1).sort_values("event_date")
    g_mut = pd.read_parquet(out_dir_2).sort_values("event_date")
    g_orig["d_str"] = pd.to_datetime(g_orig["event_date"]).dt.strftime("%Y-%m-%d")
    g_mut["d_str"] = pd.to_datetime(g_mut["event_date"]).dt.strftime("%Y-%m-%d")

    pre_orig = g_orig[g_orig["d_str"] <= cutoff_date].reset_index(drop=True)
    pre_mut = g_mut[g_mut["d_str"] <= cutoff_date].reset_index(drop=True)

    assert len(pre_orig) == len(pre_mut) > 30
    for col in MODEL_FEATURE_COLUMNS:
        diff = np.max(np.abs(pre_orig[col].to_numpy(dtype=float) - pre_mut[col].to_numpy(dtype=float)))
        assert diff == 0.0, f"Future leakage detected in feature '{col}': max diff={diff}"


def test_fixed_origin_freezes_historical_features_and_masks_unannounced_promos(ci_medallion_bundle) -> None:
    gold_df = ci_medallion_bundle["gold_df"]
    plan = build_chronological_split_plan(gold_df, horizon_max=28, n_rolling_val_origins=2)

    # Verify strict chronological ordering and non-overlap
    assert plan.rolling_val_origins[0] < plan.rolling_val_origins[1] < plan.frozen_test_origin
    assert plan.frozen_test_origin < plan.frozen_test_start_date < plan.frozen_test_end_date
    assert len(plan.frozen_test_sha256) == 64

    eval_known = build_fixed_origin_eval_frame(
        gold_df, origin_date=plan.frozen_test_origin, future_promo_known_at_origin=True
    )
    eval_masked = build_fixed_origin_eval_frame(
        gold_df, origin_date=plan.frozen_test_origin, future_promo_known_at_origin=False
    )

    # Across all 28 horizons (h=1..28) for any single series, every HISTORICAL_ORIGIN_COLS value must be frozen identically
    one_sid = eval_known["series_id"].iloc[0]
    sid_slice = eval_known[eval_known["series_id"] == one_sid]
    assert set(sid_slice["horizon_days"].tolist()) == set(range(1, 29))
    for col in HISTORICAL_ORIGIN_COLS:
        assert sid_slice[col].nunique(dropna=False) == 1, f"Historical feature '{col}' changed inside future horizon!"

    # Unannounced future promotions must be masked to 0 when unavailable at origin
    assert int(eval_masked["known_promo_flag"].sum()) == 0

    # Training frame strictly respects cutoff_date_inclusive
    tr_frame = build_direct_multihorizon_training_frame(
        gold_df, cutoff_date_inclusive=plan.primary_val_origin, origin_stride=7
    )
    assert tr_frame["target_date"].max() <= plan.primary_val_origin
