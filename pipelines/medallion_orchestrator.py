"""
End-to-End Medallion Lakehouse Orchestrator (Bronze -> Silver -> Gold).

Measures actual PySpark + Delta Lake runtime, row counts, quarantine counts, and throughput,
and persists `results/medallion_metrics.json`.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from features.gold_features import run_gold_feature_pipeline
from pipelines.bronze_ingestion import run_bronze_ingestion
from pipelines.silver_validation import run_silver_validation
from pipelines.spark_session import get_spark_session


def run_medallion_pipeline(
    repo_root: Path,
    dataset_mode: str | None = None,
    dataset_version: str | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    mode = dataset_mode or os.getenv("DATASET_MODE", "m5_local")
    if mode == "m5_local":
        raw_dir = repo_root / "data" / "raw" / "m5_prepared"
        ds_ver = dataset_version or "m5_cohort_300x1095_v1"
    elif mode == "ci_fixture":
        raw_dir = repo_root / "data" / "fixtures" / "ci_retail"
        ds_ver = dataset_version or "ci_fixture_v1"
    else:
        raise ValueError(f"Unsupported dataset_mode: {mode}. Allowed: m5_local, ci_fixture")

    lakehouse_root = Path(os.getenv("LAKEHOUSE_ROOT", str(repo_root / "data" / "lakehouse")))
    results_root = Path(os.getenv("RESULTS_ROOT", str(repo_root / "results")))
    results_root.mkdir(parents=True, exist_ok=True)

    spark = get_spark_session()
    bronze_metrics = run_bronze_ingestion(
        spark=spark,
        raw_dir=raw_dir,
        lakehouse_root=lakehouse_root,
        dataset_version=ds_ver,
    )
    silver_metrics = run_silver_validation(
        spark=spark,
        lakehouse_root=lakehouse_root,
        results_root=results_root,
        dataset_version=ds_ver,
    )
    gold_metrics = run_gold_feature_pipeline(
        spark=spark,
        lakehouse_root=lakehouse_root,
        dataset_version=ds_ver,
    )

    total_elapsed = round(time.perf_counter() - t0, 4)
    summary = {
        "orchestration_completed_at_utc": datetime.now(UTC).isoformat(),
        "execution_environment": "local_pyspark_3.5.3_delta_3.2.1 (NOT Azure Databricks)",
        "dataset_mode": mode,
        "dataset_version": ds_ver,
        "total_medallion_elapsed_seconds": total_elapsed,
        "bronze": bronze_metrics,
        "silver": silver_metrics,
        "gold": gold_metrics,
    }
    (results_root / "medallion_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"[medallion_orchestrator] Completed {ds_ver} in {total_elapsed:.2f}s | "
        f"Silver valid: {silver_metrics['silver_valid_rows']:,} | "
        f"Gold features: {gold_metrics['gold_feature_rows']:,}"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--dataset-mode", type=str, default=None)
    parser.add_argument("--dataset-version", type=str, default=None)
    args = parser.parse_args()
    run_medallion_pipeline(args.repo_root, args.dataset_mode, args.dataset_version)


if __name__ == "__main__":
    main()
