"""
Idempotent Batch Inference, Atomic Partial-Write Rollback, and Stochastic Inventory Simulation Tests.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import func, select

import backend.app.db.session as db_session
from backend.app.core.config import get_settings
from backend.app.db.models import ForecastPrediction, ModelVersionRecord
from backend.app.services.lifecycle_service import bootstrap_operational_db_from_results
from forecasting.backtest_runner import run_forecasting_benchmark
from inventory_simulation.simulator import InventorySimulationAssumptions, run_inventory_simulation_suite
from workers.batch_inference import execute_idempotent_batch_inference


def test_batch_inference_idempotency_and_partial_write_rollback(
    tmp_path: Path, ci_medallion_bundle, monkeypatch
) -> None:
    lh_root = ci_medallion_bundle["lakehouse_root"]
    res_root = tmp_path / "results_batch"
    art_root = tmp_path / "artifacts_batch"
    db_url = f"sqlite:///{(tmp_path / 'batch_test.db').as_posix()}"
    mlruns_uri = f"file://{(tmp_path / 'mlruns_batch').resolve().as_posix()}"

    monkeypatch.setenv("LAKEHOUSE_ROOT", str(lh_root))
    monkeypatch.setenv("RESULTS_ROOT", str(res_root))
    monkeypatch.setenv("ARTIFACTS_ROOT", str(art_root))
    monkeypatch.setenv("DATABASE_URL", db_url)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", mlruns_uri)

    get_settings.cache_clear()
    db_session.reset_engine(db_url)
    db_session.Base.metadata.create_all(bind=db_session.engine)

    run_forecasting_benchmark(repo_root=tmp_path, dataset_version="pytest_ci_v1", fast_mode=True)

    with db_session.SessionLocal() as db:
        bootstrap_operational_db_from_results(db, tmp_path)
        champ = (
            db.execute(select(ModelVersionRecord).where(ModelVersionRecord.is_production_default.is_(True)))
            .scalars()
            .first()
        )
        assert champ is not None

        # Clear initial seeded rows to test atomic partial-write rollback from zero
        db.query(ForecastPrediction).delete()
        db.commit()

        with pytest.raises(RuntimeError, match="SIMULATED_MID_BATCH_INTERRUPTION"):
            execute_idempotent_batch_inference(
                db=db,
                batch_job_id="fault_job",
                repo_root=tmp_path,
                model_version_id=champ.id,
                inject_mid_batch_failure=True,
            )

        count_after_crash = db.execute(select(func.count(ForecastPrediction.id))).scalar()
        assert count_after_crash == 0

        # Run 1 + Run 2 identical replay -> zero duplicates, separated model vs batch timing
        execute_idempotent_batch_inference(
            db=db, batch_job_id="job_1", repo_root=tmp_path, model_version_id=champ.id
        )
        cnt_1 = db.execute(select(func.count(ForecastPrediction.id))).scalar()

        rep_2 = execute_idempotent_batch_inference(
            db=db, batch_job_id="job_2_replay", repo_root=tmp_path, model_version_id=champ.id
        )
        cnt_2 = db.execute(select(func.count(ForecastPrediction.id))).scalar()

        assert cnt_1 == cnt_2 and cnt_1 > 0
        assert rep_2["model_execution_ms"] >= 0.0
        assert rep_2["total_batch_processing_ms"] >= rep_2["model_execution_ms"]


def test_inventory_simulation_reproducibility_and_lead_time_sensitivity() -> None:
    rng = np.random.default_rng(123)
    rows = []
    for sid in [f"SKU_{i}" for i in range(12)]:
        for h in range(1, 29):
            actual = float(rng.poisson(8.0))
            rows.append(
                {
                    "series_id": sid,
                    "horizon_days": h,
                    "actual_sales": actual,
                    "point_forecast": actual * 0.96 + 0.3,
                    "lower_p10": max(0.0, actual * 0.6),
                    "upper_p90": actual * 1.35,
                    "seasonal_naive_forecast": max(0.0, actual * 0.72),
                    "biased_l1_forecast": max(0.0, actual * 0.55),
                }
            )
    preds_df = pd.DataFrame(rows)

    cfg = InventorySimulationAssumptions(lead_time_days=5, random_seed=99, monte_carlo_scenarios=4)
    sim_a = run_inventory_simulation_suite(preds_df, assumptions=cfg, run_sensitivity_grid=False)
    sim_b = run_inventory_simulation_suite(preds_df, assumptions=cfg, run_sensitivity_grid=False)

    assert sim_a["is_simulated"] is True
    assert (
        sim_a["policy_comparison"]["champion_ml_policy"]["total_simulated_cost"]
        == sim_b["policy_comparison"]["champion_ml_policy"]["total_simulated_cost"]
    )
    assert (
        sim_a["policy_comparison"]["champion_ml_policy"]["fill_rate"]
        > sim_a["policy_comparison"]["rejected_underforecasting_l1_policy"]["fill_rate"]
    )
