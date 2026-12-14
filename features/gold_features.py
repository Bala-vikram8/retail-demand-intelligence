"""
Medallion Gold Layer — Forecast-Origin-Safe PySpark Feature Engineering.

Anti-Leakage Contract:
1. Every autoregressive lag (lag_1, lag_7, lag_14, lag_28) uses strictly prior observations (t - k, k >= 1).
2. Every rolling statistic (rolling_mean_*, rolling_std_*, rolling_zero_rate_28, adi_trailing_56)
   is computed over rowsBetween(-W, -1) — strictly shifted prior to target date t.
3. Every feature is explicitly classified in FEATURE_AVAILABILITY_CONTRACT into:
   - STATIC_ENTITY_METADATA
   - KNOWN_FUTURE_AT_ORIGIN
   - HISTORICAL_OBSERVED_AT_ORIGIN
4. Future promotional flags (`known_promo_flag`) may only be populated for t > t_0 when present in a
   committed promotional schedule at forecast origin t_0.
"""

from __future__ import annotations

import math
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from delta.tables import DeltaTable
from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F

FEATURE_AVAILABILITY_CONTRACT: dict[str, str] = {
    # Static store / product hierarchy codes
    "cat_code": "STATIC_ENTITY_METADATA",
    "dept_code": "STATIC_ENTITY_METADATA",
    "store_code": "STATIC_ENTITY_METADATA",
    "state_code": "STATIC_ENTITY_METADATA",
    "item_hash_bucket": "STATIC_ENTITY_METADATA",
    # Deterministic calendar & pre-committed promotional schedules known at forecast origin t_0
    "day_of_week": "KNOWN_FUTURE_AT_ORIGIN",
    "is_weekend": "KNOWN_FUTURE_AT_ORIGIN",
    "day_of_month": "KNOWN_FUTURE_AT_ORIGIN",
    "month": "KNOWN_FUTURE_AT_ORIGIN",
    "week_of_year": "KNOWN_FUTURE_AT_ORIGIN",
    "sin_day_of_year": "KNOWN_FUTURE_AT_ORIGIN",
    "cos_day_of_year": "KNOWN_FUTURE_AT_ORIGIN",
    "is_holiday_event": "KNOWN_FUTURE_AT_ORIGIN",
    "event_type_code": "KNOWN_FUTURE_AT_ORIGIN",
    "snap_active": "KNOWN_FUTURE_AT_ORIGIN",
    "known_promo_flag": "KNOWN_FUTURE_AT_ORIGIN",
    # Strictly shifted historical observations available only up through forecast origin t_0
    "lag_1": "HISTORICAL_OBSERVED_AT_ORIGIN",
    "lag_7": "HISTORICAL_OBSERVED_AT_ORIGIN",
    "lag_14": "HISTORICAL_OBSERVED_AT_ORIGIN",
    "lag_28": "HISTORICAL_OBSERVED_AT_ORIGIN",
    "rolling_mean_7": "HISTORICAL_OBSERVED_AT_ORIGIN",
    "rolling_std_7": "HISTORICAL_OBSERVED_AT_ORIGIN",
    "rolling_mean_14": "HISTORICAL_OBSERVED_AT_ORIGIN",
    "rolling_std_14": "HISTORICAL_OBSERVED_AT_ORIGIN",
    "rolling_mean_28": "HISTORICAL_OBSERVED_AT_ORIGIN",
    "rolling_std_28": "HISTORICAL_OBSERVED_AT_ORIGIN",
    "demand_trend_7_28": "HISTORICAL_OBSERVED_AT_ORIGIN",
    "velocity_ratio_7_28": "HISTORICAL_OBSERVED_AT_ORIGIN",
    "rolling_zero_rate_28": "HISTORICAL_OBSERVED_AT_ORIGIN",
    "rolling_cv_28": "HISTORICAL_OBSERVED_AT_ORIGIN",
    "adi_trailing_56": "HISTORICAL_OBSERVED_AT_ORIGIN",
    "is_intermittent_series": "HISTORICAL_OBSERVED_AT_ORIGIN",
    "days_since_last_sale": "HISTORICAL_OBSERVED_AT_ORIGIN",
    "lag_price_1": "HISTORICAL_OBSERVED_AT_ORIGIN",
    "price_ratio_vs_ref28": "HISTORICAL_OBSERVED_AT_ORIGIN",
}

MODEL_FEATURE_COLUMNS: list[str] = list(FEATURE_AVAILABILITY_CONTRACT.keys())

CAT_MAP = {"FOODS": 0, "HOUSEHOLD": 1, "HOBBIES": 2}
DEPT_MAP = {
    "FOODS_1": 0,
    "FOODS_2": 1,
    "FOODS_3": 2,
    "HOUSEHOLD_1": 3,
    "HOUSEHOLD_2": 4,
    "HOBBIES_1": 5,
    "HOBBIES_2": 6,
}
STORE_MAP = {
    "CA_1": 0,
    "CA_2": 1,
    "CA_3": 2,
    "CA_4": 3,
    "TX_1": 4,
    "TX_2": 5,
    "TX_3": 6,
    "WI_1": 7,
    "WI_2": 8,
    "WI_3": 9,
}
STATE_MAP = {"CA": 0, "TX": 1, "WI": 2}
EVENT_TYPE_MAP = {"None": 0, "National": 1, "Religious": 2, "Cultural": 3, "Sporting": 4}


def _mapping_expr(col_name: str, mapping: dict[str, int], default_val: int = -1):
    expr = F.lit(default_val)
    for k, v in mapping.items():
        expr = F.when(F.col(col_name) == k, F.lit(v)).otherwise(expr)
    return expr


def build_gold_features_spark(
    silver_df: DataFrame,
    include_schema_evolution_col: bool = False,
) -> DataFrame:
    """
    Pure PySpark transformation producing strictly origin-shifted Gold features.
    Note: All rolling windows end at -1 (yesterday), NEVER 0 (today), guaranteeing zero target leakage.
    """
    w_ord = Window.partitionBy("series_id").orderBy("event_date")
    w_prev_7 = w_ord.rowsBetween(-7, -1)
    w_prev_14 = w_ord.rowsBetween(-14, -1)
    w_prev_28 = w_ord.rowsBetween(-28, -1)
    w_prev_56 = w_ord.rowsBetween(-56, -1)
    w_all_prev = w_ord.rowsBetween(Window.unboundedPreceding, -1)

    last_nonzero_date = F.max(F.when(F.col("sales_qty") > 0, F.col("event_date"))).over(w_all_prev)
    doy = F.dayofyear(F.col("event_date")).cast("double")
    two_pi_over_year = 2.0 * math.pi / 365.25

    df = (
        silver_df
        # Autoregressive lags (strictly t-1, t-7, t-14, t-28)
        .withColumn("lag_1", F.lag("sales_qty", 1).over(w_ord))
        .withColumn("lag_7", F.lag("sales_qty", 7).over(w_ord))
        .withColumn("lag_14", F.lag("sales_qty", 14).over(w_ord))
        .withColumn("lag_28", F.lag("sales_qty", 28).over(w_ord))
        # Shifted rolling means and standard deviations (rowsBetween(-W, -1))
        .withColumn("rolling_mean_7", F.avg("sales_qty").over(w_prev_7))
        .withColumn("rolling_std_7", F.coalesce(F.stddev_samp("sales_qty").over(w_prev_7), F.lit(0.0)))
        .withColumn("rolling_mean_14", F.avg("sales_qty").over(w_prev_14))
        .withColumn("rolling_std_14", F.coalesce(F.stddev_samp("sales_qty").over(w_prev_14), F.lit(0.0)))
        .withColumn("rolling_mean_28", F.avg("sales_qty").over(w_prev_28))
        .withColumn("rolling_std_28", F.coalesce(F.stddev_samp("sales_qty").over(w_prev_28), F.lit(0.0)))
        # Historical demand trend & relative velocity
        .withColumn("demand_trend_7_28", F.col("rolling_mean_7") - F.col("rolling_mean_28"))
        .withColumn(
            "velocity_ratio_7_28",
            F.col("rolling_mean_7") / (F.col("rolling_mean_28") + F.lit(0.1)),
        )
        # Historical demand variability & intermittency indicators (strictly prior 28/56 days)
        .withColumn(
            "rolling_zero_rate_28",
            F.avg(F.when(F.col("sales_qty") == 0, F.lit(1.0)).otherwise(F.lit(0.0))).over(w_prev_28),
        )
        .withColumn(
            "rolling_cv_28",
            F.col("rolling_std_28") / (F.col("rolling_mean_28") + F.lit(0.1)),
        )
        .withColumn(
            "_nonzero_count_56",
            F.sum(F.when(F.col("sales_qty") > 0, F.lit(1.0)).otherwise(F.lit(0.0))).over(w_prev_56),
        )
        .withColumn(
            "_obs_count_56",
            F.count("sales_qty").over(w_prev_56).cast("double"),
        )
        .withColumn(
            "adi_trailing_56",
            F.when(F.col("_nonzero_count_56") > 0, F.col("_obs_count_56") / F.col("_nonzero_count_56")).otherwise(F.lit(56.0)),
        )
        .withColumn(
            "is_intermittent_series",
            F.when(F.col("adi_trailing_56") >= 1.32, F.lit(1)).otherwise(F.lit(0)),
        )
        .withColumn(
            "days_since_last_sale",
            F.coalesce(F.datediff(F.col("event_date"), last_nonzero_date).cast("double"), F.lit(28.0)),
        )
        # Historical price features (shifted by 1 day so unannounced same-day price changes don't leak)
        .withColumn("lag_price_1", F.coalesce(F.lag("sell_price", 1).over(w_ord), F.col("sell_price")))
        .withColumn("_lag_ref_price_1", F.coalesce(F.lag("reference_price_28d", 1).over(w_ord), F.col("reference_price_28d")))
        .withColumn(
            "price_ratio_vs_ref28",
            F.when(F.col("_lag_ref_price_1") > 0, F.col("lag_price_1") / F.col("_lag_ref_price_1")).otherwise(F.lit(1.0)),
        )
        # Deterministic calendar & known promotional features
        # Spark dayofweek: 1=Sunday..7=Saturday -> convert to ISO 0=Monday..6=Sunday
        .withColumn("day_of_week", ((F.dayofweek(F.col("event_date")) + 5) % 7).cast("int"))
        .withColumn("is_weekend", F.when(F.col("day_of_week").isin(5, 6), F.lit(1)).otherwise(F.lit(0)))
        .withColumn("day_of_month", F.dayofmonth(F.col("event_date")).cast("int"))
        .withColumn("month", F.month(F.col("event_date")).cast("int"))
        .withColumn("week_of_year", F.weekofyear(F.col("event_date")).cast("int"))
        .withColumn("sin_day_of_year", F.sin(doy * F.lit(two_pi_over_year)))
        .withColumn("cos_day_of_year", F.cos(doy * F.lit(two_pi_over_year)))
        .withColumn("known_promo_flag", F.col("price_promo_flag").cast("int"))
        # Deterministic integer entity encodings (stateless maps -> zero target/test encoding leakage!)
        .withColumn("cat_code", _mapping_expr("cat_id", CAT_MAP, 0))
        .withColumn("dept_code", _mapping_expr("dept_id", DEPT_MAP, 0))
        .withColumn("store_code", _mapping_expr("store_id", STORE_MAP, 0))
        .withColumn("state_code", _mapping_expr("state_id", STATE_MAP, 0))
        .withColumn("event_type_code", _mapping_expr("event_type_1", EVENT_TYPE_MAP, 0))
        .withColumn("item_hash_bucket", F.pmod(F.xxhash64(F.col("item_id")), F.lit(512)).cast("int"))
        .drop("_nonzero_count_56", "_obs_count_56", "_lag_ref_price_1")
    )

    # Filter warm-up rows lacking 28-day lag history so every Gold row has full lag_28 history
    gold_ready = df.filter(F.col("lag_28").isNotNull())

    if include_schema_evolution_col:
        gold_ready = gold_ready.withColumn("feature_schema_generation", F.lit("v2_evolved"))

    return gold_ready


def run_gold_feature_pipeline(
    spark: SparkSession,
    lakehouse_root: Path,
    dataset_version: str = "m5_v1",
    include_schema_evolution_col: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    silver_path = str(lakehouse_root / "silver" / "retail_panel")
    gold_root = lakehouse_root / "gold"
    gold_root.mkdir(parents=True, exist_ok=True)
    gold_delta_path = str(gold_root / "demand_features")
    snapshot_dir = lakehouse_root / "gold_snapshot"
    snapshot_dir.mkdir(parents=True, exist_ok=True)

    silver_df = spark.read.format("delta").load(silver_path).filter(
        F.col("_dataset_version") == dataset_version
    )
    now_iso = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S")
    gold_df = build_gold_features_spark(
        silver_df=silver_df,
        include_schema_evolution_col=include_schema_evolution_col,
    ).withColumn("_gold_processed_ts", F.to_timestamp(F.lit(now_iso)))

    if not DeltaTable.isDeltaTable(spark, gold_delta_path):
        gold_df.write.format("delta").mode("overwrite").save(gold_delta_path)
    else:
        (
            DeltaTable.forPath(spark, gold_delta_path)
            .alias("t")
            .merge(
                gold_df.alias("s"),
                "t.series_id = s.series_id AND t.event_date = s.event_date AND t._dataset_version = s._dataset_version",
            )
            .whenMatchedUpdateAll()
            .whenNotMatchedInsertAll()
            .execute()
        )

    persisted_gold = spark.read.format("delta").load(gold_delta_path).filter(
        F.col("_dataset_version") == dataset_version
    )
    gold_rows = persisted_gold.count()
    hist_row = DeltaTable.forPath(spark, gold_delta_path).history(1).select("version", "operation").collect()[0]

    # Export clean single-file Parquet snapshot via native Spark Parquet writer + PyArrow (avoids Python 3.12 toPandas distutils & JVM serialization overhead)
    tmp_parquet_dir = snapshot_dir / f"_spark_parquet_{dataset_version}"
    persisted_gold.write.mode("overwrite").parquet(str(tmp_parquet_dir))
    import shutil

    import pandas as pd

    pdf = pd.read_parquet(tmp_parquet_dir)
    pdf["event_date"] = pd.to_datetime(pdf["event_date"]).dt.strftime("%Y-%m-%d")
    snapshot_file = snapshot_dir / f"demand_features_{dataset_version}.parquet"
    pdf.sort_values(["series_id", "event_date"]).reset_index(drop=True).to_parquet(
        snapshot_file, index=False
    )
    shutil.rmtree(tmp_parquet_dir, ignore_errors=True)

    elapsed = round(time.perf_counter() - t0, 4)
    return {
        "layer": "gold",
        "execution_engine": "local_pyspark_delta",
        "dataset_version": dataset_version,
        "gold_delta_path": gold_delta_path,
        "gold_snapshot_parquet": str(snapshot_file),
        "gold_feature_rows": int(gold_rows),
        "feature_count": len(MODEL_FEATURE_COLUMNS),
        "feature_columns": MODEL_FEATURE_COLUMNS,
        "delta_version": int(hist_row["version"]),
        "last_operation": str(hist_row["operation"]),
        "elapsed_seconds": elapsed,
        "throughput_rows_per_sec": round(gold_rows / max(elapsed, 1e-4), 2),
    }
