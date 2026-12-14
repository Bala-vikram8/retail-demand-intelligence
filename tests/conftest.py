"""
Shared Pytest Fixtures — Real PySpark 3.5 + Delta Lake 3.2, Real MLflow, and Isolated Operational DB.
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import pytest

from features.gold_features import run_gold_feature_pipeline
from pipelines.bronze_ingestion import run_bronze_ingestion
from pipelines.silver_validation import run_silver_validation
from pipelines.spark_session import get_spark_session
from scripts.generate_ci_fixture import generate_ci_fixture


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def spark_session():
    os.environ.setdefault("SPARK_MASTER", "local[2]")
    os.environ.setdefault("SPARK_SQL_SHUFFLE_PARTITIONS", "4")
    spark = get_spark_session("PytestEnterpriseRetailSuite")
    yield spark


@pytest.fixture(scope="session")
def ci_medallion_bundle(tmp_path_factory, repo_root: Path, spark_session):
    """
    Executes a real end-to-end Bronze -> Silver -> Gold PySpark + Delta Lake pipeline
    once per test session on the deterministic CI fixture.
    """
    fixture_dir = repo_root / "data" / "fixtures" / "ci_retail"
    if not (fixture_dir / "sales_raw.parquet").exists():
        generate_ci_fixture(repo_root)

    work_dir = tmp_path_factory.mktemp("medallion_session")
    lh_root = work_dir / "lakehouse"
    res_root = work_dir / "results"

    b_meta = run_bronze_ingestion(
        spark=spark_session,
        raw_dir=fixture_dir,
        lakehouse_root=lh_root,
        dataset_version="pytest_ci_v1",
    )
    s_meta = run_silver_validation(
        spark=spark_session,
        lakehouse_root=lh_root,
        results_root=res_root,
        dataset_version="pytest_ci_v1",
    )
    g_meta = run_gold_feature_pipeline(
        spark=spark_session,
        lakehouse_root=lh_root,
        dataset_version="pytest_ci_v1",
    )
    gold_pdf = pd.read_parquet(g_meta["gold_snapshot_parquet"])
    return {
        "lakehouse_root": lh_root,
        "results_root": res_root,
        "bronze": b_meta,
        "silver": s_meta,
        "gold": g_meta,
        "gold_df": gold_pdf,
    }
