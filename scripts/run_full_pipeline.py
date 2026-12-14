"""
Reproducible End-to-End Enterprise Retail Demand Intelligence Pipeline Orchestrator (Section 10).

Executes all 16 lifecycle stages in deterministic chronological order:
1. Dataset verification / SHA-256 manifest generation (`m5_local` or `ci_fixture`)
2. Bronze Delta Lake ingestion
3. Silver Delta Lake schema validation, deduplication & auditable quarantine
4. Gold Delta Lake origin-shifted feature engineering
5. Chronological splitting & frozen test SHA-256 verification
6. Statistical baseline evaluation (`SeasonalNaive_7d`, `MovingAverage_28d`, `ExponentialSmoothing_ETS`)
7. Global & local ML training (`HistGradientBoosting`, `XGBoost`, `LightGBM`, `LightGBM_L1_MedianBiased`)
8. Validation model selection & 5-rule accuracy + directional bias quality gate
9. Untouched frozen test evaluation + 7-day moving-block bootstrap 95% CIs + segmented metrics
10. MLflow experiment tracking & artifact SHA-256 registration
11. Operational DB synchronization & idempotent batch inference persistence
12. Stochastic `(R, s, S)` inventory policy simulation & 27-scenario sensitivity grid
13. Feature PSI/KS, demand shift & realized performance monitoring snapshot
14. Controlled model promotion & rollback verification
15. 15 controlled engineering failure experiments
16. 12-control RBAC, fail-closed startup & artifact security verification
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import backend.app.db.session as db_session
from backend.app.services.lifecycle_service import (
    bootstrap_operational_db_from_results,
    compute_and_persist_monitoring,
)
from forecasting.backtest_runner import run_forecasting_benchmark
from inventory_simulation.simulator import run_and_persist_inventory_simulation
from pipelines.medallion_orchestrator import run_medallion_pipeline
from scripts.generate_ci_fixture import generate_ci_fixture
from scripts.prepare_m5_dataset import prepare_m5
from scripts.run_failure_experiments import run_all_15_failure_experiments
from scripts.run_security_verification import run_security_verification
from workers.batch_inference import execute_idempotent_batch_inference


def main() -> None:
    parser = argparse.ArgumentParser(description="Run complete Enterprise Retail Demand Intelligence pipeline.")
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--dataset-mode", choices=["m5_local", "ci_fixture"], default=os.getenv("DATASET_MODE", "m5_local"))
    parser.add_argument("--fast-mode", action="store_true")
    parser.add_argument("--skip-failure-suite", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    root = args.repo_root

    print("=== [Stage 1] Dataset Preparation & SHA-256 Manifest ===")
    generate_ci_fixture(root)
    if args.dataset_mode == "m5_local":
        prepare_m5(root)

    print("=== [Stages 2-4] PySpark + Delta Lake Medallion (Bronze -> Silver -> Gold) ===")
    med = run_medallion_pipeline(repo_root=root, dataset_mode=args.dataset_mode)
    ds_ver = med["dataset_version"]

    print("=== [Stages 5-10] Chronological Backtesting, Baselines, ML Models, Quality Gates & MLflow ===")
    run_forecasting_benchmark(repo_root=root, dataset_version=ds_ver, fast_mode=args.fast_mode)

    print("=== [Stage 11] Stochastic Inventory Policy Simulation & Sensitivity Grid ===")
    run_and_persist_inventory_simulation(repo_root=root, dataset_version=ds_ver)

    print("=== [Stages 12-14] Operational DB Sync, Idempotent Batch Inference & Drift Monitoring ===")
    db_session.Base.metadata.create_all(bind=db_session.engine)
    with db_session.SessionLocal() as db:
        bootstrap_operational_db_from_results(db, root)
        execute_idempotent_batch_inference(db=db, batch_job_id="orchestrated_batch_v1", repo_root=root)
        compute_and_persist_monitoring(db=db, repo_root=root, simulate_unarrived_actuals=False)

    if not args.skip_failure_suite:
        print("=== [Stage 15] 15 Controlled Engineering Failure Experiments ===")
        run_all_15_failure_experiments(root)

    print("=== [Stage 16] 12-Control Security & RBAC Governance Verification ===")
    run_security_verification(root)

    total_sec = round(time.perf_counter() - t0, 2)
    print(f"=== COMPLETE PIPELINE SUCCEEDED IN {total_sec:.2f}s ===")


if __name__ == "__main__":
    main()
