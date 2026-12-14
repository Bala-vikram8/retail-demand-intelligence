"""
Real PySpark 3.5 + Delta Lake 3.2 Medallion Data Transformation, Quarantine, Idempotency & Schema Evolution Tests.
"""

from __future__ import annotations

from pathlib import Path

from pyspark.sql import functions as F

from features.gold_features import run_gold_feature_pipeline
from pipelines.bronze_ingestion import run_bronze_ingestion
from pipelines.silver_validation import run_silver_validation


def test_bronze_idempotent_reingestion(tmp_path: Path, repo_root: Path, spark_session) -> None:
    fixture_dir = repo_root / "data" / "fixtures" / "ci_retail"
    lh = tmp_path / "lh_idem"

    run_1 = run_bronze_ingestion(spark_session, fixture_dir, lh, dataset_version="idem_v1")
    run_2 = run_bronze_ingestion(spark_session, fixture_dir, lh, dataset_version="idem_v1")

    assert run_1["tables"]["sales"]["total_rows"] > 5000
    assert run_1["tables"]["sales"]["total_rows"] == run_2["tables"]["sales"]["total_rows"]
    assert run_2["tables"]["sales"]["delta_version"] >= run_1["tables"]["sales"]["delta_version"]


def test_silver_deduplication_quarantine_and_missing_price_imputation(
    tmp_path: Path, repo_root: Path, spark_session
) -> None:
    fixture_dir = repo_root / "data" / "fixtures" / "ci_retail"
    lh = tmp_path / "lh_dq"
    res = tmp_path / "res_dq"

    base_sales = spark_session.read.parquet(str(fixture_dir / "sales_raw.parquet"))
    # Inject duplicates, negative sales, malformed dates, null PKs, and null prices
    dup_rows = base_sales.limit(10).withColumn("sales_qty", F.col("sales_qty") + F.lit(50))
    neg_rows = base_sales.limit(6).withColumn("date", F.lit("2017-01-01")).withColumn("sales_qty", F.lit(-5))
    bad_date_rows = base_sales.limit(4).withColumn("date", F.lit("NOT_A_DATE"))
    null_price_rows = base_sales.limit(8).withColumn("sell_price", F.lit(None).cast("double"))

    dirty = dup_rows.unionByName(neg_rows).unionByName(bad_date_rows).unionByName(null_price_rows)
    run_bronze_ingestion(spark_session, fixture_dir, lh, dataset_version="dq_v1", extra_sales_df=dirty)
    dq = run_silver_validation(spark_session, lh, res, dataset_version="dq_v1")

    reasons = dq["quarantine_breakdown_by_reason"]
    assert reasons.get("DUPLICATE_SERIES_DATE", 0) >= 10
    assert reasons.get("NEGATIVE_SALES_QTY", 0) == 6
    assert reasons.get("MALFORMED_DATE", 0) == 4

    silver_df = spark_session.read.format("delta").load(str(lh / "silver" / "retail_panel"))
    assert silver_df.filter(F.col("sell_price").isNull()).count() == 0
    assert silver_df.filter(F.col("sales_qty") < 0).count() == 0
    assert dq["price_imputed_rows"] > 0


def test_delta_schema_evolution_on_gold_table(tmp_path: Path, repo_root: Path, spark_session) -> None:
    fixture_dir = repo_root / "data" / "fixtures" / "ci_retail"
    lh = tmp_path / "lh_evolve"
    res = tmp_path / "res_evolve"

    run_bronze_ingestion(spark_session, fixture_dir, lh, dataset_version="ev_v1")
    run_silver_validation(spark_session, lh, res, dataset_version="ev_v1")

    g1 = run_gold_feature_pipeline(spark_session, lh, dataset_version="ev_v1", include_schema_evolution_col=False)
    cols_v1 = spark_session.read.format("delta").load(g1["gold_delta_path"]).columns
    assert "feature_schema_generation" not in cols_v1

    g2 = run_gold_feature_pipeline(spark_session, lh, dataset_version="ev_v1", include_schema_evolution_col=True)
    evolved_df = spark_session.read.format("delta").load(g2["gold_delta_path"])
    assert "feature_schema_generation" in evolved_df.columns
    assert g1["gold_feature_rows"] == g2["gold_feature_rows"]
