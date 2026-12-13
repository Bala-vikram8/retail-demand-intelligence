"""
Medallion Silver Layer — PySpark Schema Validation, Normalization, Deduplication & Quarantine.

Responsibilities:
1. Enforce strict schema and business rules on Bronze tables.
2. Normalize store, product, department, category, state, and ISO date attributes.
3. Detect duplicate (series_id, event_date) transactions and route excess duplicates + invalid records
   into an auditable Delta Lake table (`silver/quarantine`) with explicit `rejection_reason`.
4. Impute rare missing prices transparently (`price_imputed_flag`) and flag extended zero-sale streaks
   (`potential_stockout_or_delist_flag`) without fabricating demand.
5. Persist idempotent `silver/retail_panel` via Delta MERGE and emit structured data quality metrics.
"""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from delta.tables import DeltaTable
from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F


def run_silver_validation(
    spark: SparkSession,
    lakehouse_root: Path,
    results_root: Path,
    dataset_version: str = "m5_v1",
) -> dict[str, Any]:
    t0 = time.perf_counter()
    bronze_root = lakehouse_root / "bronze"
    silver_root = lakehouse_root / "silver"
    silver_root.mkdir(parents=True, exist_ok=True)
    results_root.mkdir(parents=True, exist_ok=True)

    sales_b = spark.read.format("delta").load(str(bronze_root / "sales")).filter(
        F.col("_dataset_version") == dataset_version
    )
    products_b = spark.read.format("delta").load(str(bronze_root / "products")).filter(
        F.col("_dataset_version") == dataset_version
    )
    stores_b = spark.read.format("delta").load(str(bronze_root / "stores")).filter(
        F.col("_dataset_version") == dataset_version
    )
    calendar_b = spark.read.format("delta").load(str(bronze_root / "calendar")).filter(
        F.col("_dataset_version") == dataset_version
    )
    promos_b = spark.read.format("delta").load(str(bronze_root / "promotions_prices")).filter(
        F.col("_dataset_version") == dataset_version
    )

    bronze_input_count = sales_b.count()

    # Normalize identifiers and parse ISO dates
    normalized = (
        sales_b.withColumn("series_id", F.trim(F.col("series_id")))
        .withColumn("item_id", F.upper(F.trim(F.col("item_id"))))
        .withColumn("store_id", F.upper(F.trim(F.col("store_id"))))
        .withColumn("event_date", F.to_date(F.trim(F.col("date")), "yyyy-MM-dd"))
        .withColumn("sales_qty_num", F.col("sales_qty").cast("double"))
        .withColumn("sell_price_num", F.col("sell_price").cast("double"))
    )

    # Row-level validation rule indicators
    cond_null_pk = (
        F.col("series_id").isNull()
        | (F.col("series_id") == "")
        | F.col("item_id").isNull()
        | (F.col("item_id") == "")
        | F.col("store_id").isNull()
        | (F.col("store_id") == "")
        | F.col("date").isNull()
    )
    cond_bad_date = F.col("date").isNotNull() & F.col("event_date").isNull()
    cond_neg_sales = F.col("sales_qty_num").isNull() | (F.col("sales_qty_num") < 0)
    cond_bad_price = F.col("sell_price_num").isNotNull() & (F.col("sell_price_num") <= 0)

    checked = normalized.withColumn(
        "_rule_violation",
        F.concat_ws(
            ";",
            F.when(cond_null_pk, F.lit("NULL_PRIMARY_KEY")),
            F.when(cond_bad_date, F.lit("MALFORMED_DATE")),
            F.when(cond_neg_sales, F.lit("NEGATIVE_SALES_QTY")),
            F.when(cond_bad_price, F.lit("INVALID_SELL_PRICE")),
        ),
    )

    rule_failed = checked.filter(F.col("_rule_violation") != "").withColumn(
        "rejection_reason", F.col("_rule_violation")
    )
    rule_valid = checked.filter(F.col("_rule_violation") == "")

    # Deduplicate (series_id, event_date) deterministically keeping latest _ingestion_ts
    dedup_win = Window.partitionBy("series_id", "event_date").orderBy(
        F.col("_ingestion_ts").desc(), F.col("_raw_record_hash").desc()
    )
    ranked = rule_valid.withColumn("_dup_rank", F.row_number().over(dedup_win))
    duplicates_rejected = (
        ranked.filter(F.col("_dup_rank") > 1)
        .drop("_dup_rank")
        .withColumn("rejection_reason", F.lit("DUPLICATE_SERIES_DATE"))
    )
    clean_sales = ranked.filter(F.col("_dup_rank") == 1).drop("_dup_rank", "_rule_violation")

    quarantine_cols = [
        "series_id",
        "item_id",
        "store_id",
        "date",
        "sales_qty",
        "sell_price",
        "rejection_reason",
        "_raw_record_hash",
        "_source_file",
        "_dataset_version",
        "_batch_id",
        "_ingestion_ts",
    ]
    now_iso = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S")
    quarantine_batch = (
        rule_failed.select(*quarantine_cols)
        .unionByName(duplicates_rejected.select(*quarantine_cols))
        .withColumn("quarantined_at_utc", F.to_timestamp(F.lit(now_iso)))
    )

    quarantine_path = str(silver_root / "quarantine")
    if not DeltaTable.isDeltaTable(spark, quarantine_path):
        quarantine_batch.write.format("delta").mode("overwrite").save(quarantine_path)
    else:
        (
            DeltaTable.forPath(spark, quarantine_path)
            .alias("t")
            .merge(
                quarantine_batch.dropDuplicates(["_dataset_version", "_raw_record_hash", "rejection_reason"]).alias("s"),
                "t._dataset_version = s._dataset_version AND t._raw_record_hash = s._raw_record_hash AND t.rejection_reason = s.rejection_reason",
            )
            .whenNotMatchedInsertAll()
            .execute()
        )

    # Normalize dimension & covariate tables
    products_norm = (
        products_b.select(
            F.upper(F.trim(F.col("item_id"))).alias("item_id"),
            F.upper(F.trim(F.col("dept_id"))).alias("dept_id"),
            F.upper(F.trim(F.col("cat_id"))).alias("cat_id"),
        )
        .dropDuplicates(["item_id"])
    )
    stores_norm = (
        stores_b.select(
            F.upper(F.trim(F.col("store_id"))).alias("store_id"),
            F.upper(F.trim(F.col("state_id"))).alias("state_id"),
        )
        .dropDuplicates(["store_id"])
    )
    calendar_norm = (
        calendar_b.select(
            F.to_date(F.trim(F.col("date")), "yyyy-MM-dd").alias("event_date"),
            F.col("wm_yr_wk").cast("int").alias("wm_yr_wk_cal"),
            F.trim(F.col("weekday")).alias("weekday"),
            F.col("wday").cast("int").alias("wday"),
            F.col("month").cast("int").alias("month"),
            F.col("year").cast("int").alias("year"),
            F.col("event_name_1"),
            F.col("event_type_1"),
            F.col("snap_CA").cast("int").alias("snap_CA"),
            F.col("snap_TX").cast("int").alias("snap_TX"),
            F.col("snap_WI").cast("int").alias("snap_WI"),
        )
        .filter(F.col("event_date").isNotNull())
        .dropDuplicates(["event_date"])
    )
    promos_norm = (
        promos_b.select(
            F.trim(F.col("series_id")).alias("series_id"),
            F.to_date(F.trim(F.col("date")), "yyyy-MM-dd").alias("event_date"),
            F.col("reference_price_28d").cast("double").alias("reference_price_28d"),
            F.col("markdown_pct").cast("double").alias("markdown_pct"),
            F.col("price_promo_flag").cast("int").alias("price_promo_flag"),
            F.col("snap_active").cast("int").alias("snap_active_raw"),
        )
        .filter(F.col("event_date").isNotNull())
        .dropDuplicates(["series_id", "event_date"])
    )

    joined = (
        clean_sales.join(products_norm, on="item_id", how="left")
        .join(stores_norm, on="store_id", how="left")
        .join(calendar_norm, on="event_date", how="left")
        .join(promos_norm, on=["series_id", "event_date"], how="left")
    )

    # Price missingness handling: forward-fill within series, fallback to department average
    series_ord = Window.partitionBy("series_id").orderBy("event_date").rowsBetween(Window.unboundedPreceding, 0)
    series_all = Window.partitionBy("series_id")
    dept_win = Window.partitionBy("dept_id")

    ffill_price = F.last("sell_price_num", ignorenulls=True).over(series_ord)
    series_avg_price = F.avg("sell_price_num").over(series_all)
    dept_avg_price = F.avg("sell_price_num").over(dept_win)

    joined = (
        joined.withColumn("price_imputed_flag", F.when(F.col("sell_price_num").isNull(), F.lit(1)).otherwise(F.lit(0)))
        .withColumn(
            "sell_price_clean",
            F.round(F.coalesce(F.col("sell_price_num"), ffill_price, series_avg_price, dept_avg_price, F.lit(1.0)), 4),
        )
        .withColumn(
            "snap_active",
            F.coalesce(
                F.col("snap_active_raw"),
                F.when(F.col("state_id") == "CA", F.col("snap_CA"))
                .when(F.col("state_id") == "TX", F.col("snap_TX"))
                .otherwise(F.col("snap_WI")),
                F.lit(0),
            ),
        )
        .withColumn("price_promo_flag", F.coalesce(F.col("price_promo_flag"), F.lit(0)))
        .withColumn("markdown_pct", F.coalesce(F.col("markdown_pct"), F.lit(0.0)))
        .withColumn("reference_price_28d", F.coalesce(F.col("reference_price_28d"), F.col("sell_price_clean")))
        .withColumn("is_holiday_event", F.when(F.col("event_name_1").isNotNull() & (F.col("event_name_1") != ""), F.lit(1)).otherwise(F.lit(0)))
    )

    # Flag 21-day trailing zero-sale streaks on previously active SKUs as potential stockout/delist censoring
    prior_21 = Window.partitionBy("series_id").orderBy("event_date").rowsBetween(-20, 0)
    cum_prior = Window.partitionBy("series_id").orderBy("event_date").rowsBetween(Window.unboundedPreceding, -21)
    joined = joined.withColumn(
        "potential_stockout_or_delist_flag",
        F.when(
            (F.sum("sales_qty_num").over(prior_21) == 0) & (F.coalesce(F.sum("sales_qty_num").over(cum_prior), F.lit(0.0)) > 0),
            F.lit(1),
        ).otherwise(F.lit(0)),
    )

    silver_panel = joined.select(
        "series_id",
        "item_id",
        F.coalesce(F.col("dept_id"), F.lit("UNKNOWN_DEPT")).alias("dept_id"),
        F.coalesce(F.col("cat_id"), F.lit("UNKNOWN_CAT")).alias("cat_id"),
        "store_id",
        F.coalesce(F.col("state_id"), F.lit("NA")).alias("state_id"),
        "event_date",
        F.coalesce(F.col("wm_yr_wk").cast("int"), F.col("wm_yr_wk_cal"), F.lit(0)).alias("wm_yr_wk"),
        F.col("sales_qty_num").alias("sales_qty"),
        F.col("sell_price_clean").alias("sell_price"),
        "reference_price_28d",
        "markdown_pct",
        "price_promo_flag",
        "price_imputed_flag",
        "snap_active",
        "is_holiday_event",
        F.coalesce(F.col("event_type_1"), F.lit("None")).alias("event_type_1"),
        "potential_stockout_or_delist_flag",
        "_dataset_version",
        "_batch_id",
        F.to_timestamp(F.lit(now_iso)).alias("_silver_processed_ts"),
    )

    silver_panel_path = str(silver_root / "retail_panel")
    if not DeltaTable.isDeltaTable(spark, silver_panel_path):
        silver_panel.write.format("delta").mode("overwrite").save(silver_panel_path)
    else:
        (
            DeltaTable.forPath(spark, silver_panel_path)
            .alias("t")
            .merge(
                silver_panel.alias("s"),
                "t.series_id = s.series_id AND t.event_date = s.event_date AND t._dataset_version = s._dataset_version",
            )
            .whenMatchedUpdateAll()
            .whenNotMatchedInsertAll()
            .execute()
        )

    persisted_silver = spark.read.format("delta").load(silver_panel_path).filter(
        F.col("_dataset_version") == dataset_version
    )
    persisted_quarantine = spark.read.format("delta").load(quarantine_path).filter(
        F.col("_dataset_version") == dataset_version
    )

    silver_count = persisted_silver.count()
    quarantine_count = persisted_quarantine.count()
    reason_rows = persisted_quarantine.groupBy("rejection_reason").count().collect()
    quarantine_by_reason = {str(r["rejection_reason"]): int(r["count"]) for r in reason_rows}

    agg_stats = persisted_silver.agg(
        F.sum("price_imputed_flag").alias("imputed_prices"),
        F.sum("potential_stockout_or_delist_flag").alias("potential_stockout_days"),
        F.countDistinct("series_id").alias("distinct_series"),
        F.countDistinct("item_id").alias("distinct_items"),
        F.countDistinct("store_id").alias("distinct_stores"),
        F.min("event_date").alias("min_date"),
        F.max("event_date").alias("max_date"),
    ).collect()[0]

    elapsed = round(time.perf_counter() - t0, 4)
    completeness_ratio = round(silver_count / max(bronze_input_count, 1), 6)

    dq_report = {
        "layer": "silver",
        "execution_engine": "local_pyspark_delta",
        "dataset_version": dataset_version,
        "evaluated_at_utc": now_iso,
        "bronze_sales_input_rows": int(bronze_input_count),
        "silver_valid_rows": int(silver_count),
        "quarantined_rows_total": int(quarantine_count),
        "quarantine_breakdown_by_reason": quarantine_by_reason,
        "data_completeness_ratio": completeness_ratio,
        "duplicate_rate": round(quarantine_by_reason.get("DUPLICATE_SERIES_DATE", 0) / max(bronze_input_count, 1), 6),
        "price_imputed_rows": int(agg_stats["imputed_prices"] or 0),
        "price_imputed_rate": round(int(agg_stats["imputed_prices"] or 0) / max(silver_count, 1), 6),
        "potential_stockout_or_delist_days": int(agg_stats["potential_stockout_days"] or 0),
        "distinct_series": int(agg_stats["distinct_series"] or 0),
        "distinct_products": int(agg_stats["distinct_items"] or 0),
        "distinct_stores": int(agg_stats["distinct_stores"] or 0),
        "min_event_date": str(agg_stats["min_date"]),
        "max_event_date": str(agg_stats["max_date"]),
        "stockout_censoring_disclosure": (
            "Observed retail sales do not establish unconstrained customer demand when shelf stock is depleted. "
            "Extended >=21-day zero-sale runs are flagged diagnostically via potential_stockout_or_delist_flag."
        ),
        "elapsed_seconds": elapsed,
        "throughput_rows_per_sec": round(silver_count / max(elapsed, 1e-4), 2),
    }

    (results_root / "data_quality_report.json").write_text(json.dumps(dq_report, indent=2), encoding="utf-8")
    return dq_report
