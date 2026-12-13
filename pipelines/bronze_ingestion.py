"""
Medallion Bronze Layer — Raw PySpark + Delta Lake Ingestion.

Responsibilities:
- Ingest raw sales, product metadata, store metadata, calendar schedules, and promotions/prices.
- Attach immutable provenance metadata (_ingestion_ts, _source_file, _dataset_version, _batch_id, _raw_record_hash).
- Guarantee idempotent ingestion via Delta Lake MERGE INTO on (_dataset_version, _raw_record_hash).
- Support controlled Delta Lake schema evolution (mergeSchema=true).
"""

from __future__ import annotations

import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from delta.tables import DeltaTable
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F


BRONZE_TABLE_SPECS: dict[str, dict[str, Any]] = {
    "sales": {
        "file_name": "sales_raw.parquet",
        "natural_cols": ["series_id", "item_id", "store_id", "date", "d", "wm_yr_wk", "sales_qty", "sell_price"],
    },
    "products": {
        "file_name": "products_raw.parquet",
        "natural_cols": ["item_id", "dept_id", "cat_id"],
    },
    "stores": {
        "file_name": "stores_raw.parquet",
        "natural_cols": ["store_id", "state_id"],
    },
    "calendar": {
        "file_name": "calendar_raw.parquet",
        "natural_cols": ["d", "date", "wm_yr_wk", "weekday", "wday", "month", "year", "event_name_1", "event_type_1", "snap_CA", "snap_TX", "snap_WI"],
    },
    "promotions_prices": {
        "file_name": "promotions_prices_raw.parquet",
        "natural_cols": ["series_id", "item_id", "store_id", "date", "wm_yr_wk", "sell_price", "reference_price_28d", "markdown_pct", "price_promo_flag", "snap_active"],
    },
}


def attach_provenance(
    df: DataFrame,
    hash_cols: list[str],
    source_file: str,
    dataset_version: str,
    batch_id: str,
    ingestion_ts_iso: str,
) -> DataFrame:
    safe_exprs = [F.coalesce(F.col(c).cast("string"), F.lit("__NULL__")) for c in hash_cols if c in df.columns]
    record_hash = F.sha2(F.concat_ws("||", *safe_exprs), 256)
    return (
        df.withColumn("_raw_record_hash", record_hash)
        .withColumn("_source_file", F.lit(source_file))
        .withColumn("_dataset_version", F.lit(dataset_version))
        .withColumn("_batch_id", F.lit(batch_id))
        .withColumn("_ingestion_ts", F.to_timestamp(F.lit(ingestion_ts_iso)))
    )


def upsert_bronze_delta(
    spark: SparkSession,
    staged_df: DataFrame,
    target_path: Path,
) -> dict[str, Any]:
    target_str = str(target_path)
    t0 = time.perf_counter()

    # Deduplicate exact identical records inside the incoming batch first
    dedup_incoming = staged_df.dropDuplicates(["_dataset_version", "_raw_record_hash"])

    if not DeltaTable.isDeltaTable(spark, target_str):
        (
            dedup_incoming.write.format("delta")
            .mode("overwrite")
            .option("overwriteSchema", "true")
            .save(target_str)
        )
    else:
        delta_tbl = DeltaTable.forPath(spark, target_str)
        (
            delta_tbl.alias("target")
            .merge(
                dedup_incoming.alias("src"),
                "target._dataset_version = src._dataset_version AND target._raw_record_hash = src._raw_record_hash",
            )
            .whenNotMatchedInsertAll()
            .execute()
        )

    final_df = spark.read.format("delta").load(target_str)
    total_rows = final_df.count()
    hist_row = DeltaTable.forPath(spark, target_str).history(1).select("version", "operation").collect()[0]
    elapsed = round(time.perf_counter() - t0, 4)

    return {
        "delta_path": target_str,
        "total_rows": int(total_rows),
        "delta_version": int(hist_row["version"]),
        "last_operation": str(hist_row["operation"]),
        "elapsed_seconds": elapsed,
        "throughput_rows_per_sec": round(total_rows / max(elapsed, 1e-4), 2),
    }


def run_bronze_ingestion(
    spark: SparkSession,
    raw_dir: Path,
    lakehouse_root: Path,
    dataset_version: str = "m5_v1",
    batch_id: str | None = None,
    extra_sales_df: DataFrame | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    batch_id = batch_id or f"bronze_{uuid.uuid4().hex[:10]}"
    ingestion_ts_iso = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S")
    bronze_root = lakehouse_root / "bronze"
    bronze_root.mkdir(parents=True, exist_ok=True)

    table_metrics: dict[str, Any] = {}
    total_ingested_rows = 0

    for table_name, spec in BRONZE_TABLE_SPECS.items():
        src_path = raw_dir / spec["file_name"]
        if not src_path.exists():
            raise FileNotFoundError(f"Missing raw landing table for Bronze ingestion: {src_path}")

        raw_df = spark.read.parquet(str(src_path))
        if table_name == "sales" and extra_sales_df is not None:
            raw_df = raw_df.unionByName(extra_sales_df, allowMissingColumns=True)

        staged = attach_provenance(
            df=raw_df,
            hash_cols=spec["natural_cols"],
            source_file=spec["file_name"],
            dataset_version=dataset_version,
            batch_id=batch_id,
            ingestion_ts_iso=ingestion_ts_iso,
        )
        metrics = upsert_bronze_delta(
            spark=spark,
            staged_df=staged,
            target_path=bronze_root / table_name,
        )
        table_metrics[table_name] = metrics
        total_ingested_rows += metrics["total_rows"]

    total_elapsed = round(time.perf_counter() - t0, 4)
    return {
        "layer": "bronze",
        "execution_engine": "local_pyspark_delta",
        "dataset_version": dataset_version,
        "batch_id": batch_id,
        "ingested_at_utc": ingestion_ts_iso,
        "total_rows_across_tables": total_ingested_rows,
        "total_elapsed_seconds": total_elapsed,
        "aggregate_throughput_rows_per_sec": round(total_ingested_rows / max(total_elapsed, 1e-4), 2),
        "tables": table_metrics,
    }
