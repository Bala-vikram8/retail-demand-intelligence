"""
Local PySpark 3.5 + Delta Lake 3.2 session factory.

Explicitly configured for deterministic single-node / container execution (`local[*]`).
Never described or reported as an Azure Databricks runtime.
"""

from __future__ import annotations

import os

from pyspark.sql import SparkSession


def get_spark_session(app_name: str = "EnterpriseRetailDemandIntelligence") -> SparkSession:
    master = os.getenv("SPARK_MASTER", "local[4]")
    driver_mem = os.getenv("SPARK_DRIVER_MEMORY", "3g")
    shuffle_parts = os.getenv("SPARK_SQL_SHUFFLE_PARTITIONS", "8")

    builder = (
        SparkSession.builder.appName(app_name)
        .master(master)
        .config("spark.driver.memory", driver_mem)
        .config("spark.sql.shuffle.partitions", shuffle_parts)
        .config("spark.default.parallelism", shuffle_parts)
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
        .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog")
        .config("spark.databricks.delta.retentionDurationCheck.enabled", "false")
        .config("spark.databricks.delta.schema.autoMerge.enabled", "true")
        .config("spark.ui.enabled", "false")
    )
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    return spark
