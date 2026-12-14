"""
Forecasting Metrics, Baselines, ML Models, Horizon Parity & Live MLflow Tracking Integration Tests.
"""

from __future__ import annotations

from pathlib import Path

import mlflow
import numpy as np

from evaluation.metrics import (
    compute_core_metrics,
)
from forecasting.backtest_runner import run_forecasting_benchmark


def test_metrics_zero_denominator_and_ratio_of_sums_wape() -> None:
    # Zero denominator safety
    z_res = compute_core_metrics(np.zeros(10), np.array([0.0, 1.0] * 5))
    assert z_res["zero_denominator"] is True
    assert z_res["wape"] is None
    assert z_res["signed_bias"] is None
    assert z_res["mae"] == 0.5

    # Ratio-of-sums WAPE vs erroneous average of item MAPEs:
    # Item A sells 1 unit, forecast 2 (100% item MAPE, abs err = 1)
    # Item B sells 99 units, forecast 99 (0% item MAPE, abs err = 0)
    # True WAPE = (1 + 0) / (1 + 99) = 0.01 (1%), NOT mean(100%, 0%) = 50%!
    y_true = np.array([1.0, 99.0])
    y_pred = np.array([2.0, 99.0])
    m = compute_core_metrics(y_true, y_pred)
    assert m["wape"] == 0.01
    assert m["signed_bias"] == 0.01


def test_baselines_ml_models_horizon_parity_and_mlflow_tracking(tmp_path: Path, ci_medallion_bundle, monkeypatch) -> None:
    lh_root = ci_medallion_bundle["lakehouse_root"]
    res_root = tmp_path / "results"
    art_root = tmp_path / "artifacts"
    mlruns_uri = f"file://{(tmp_path / 'mlruns').resolve().as_posix()}"

    monkeypatch.setenv("LAKEHOUSE_ROOT", str(lh_root))
    monkeypatch.setenv("RESULTS_ROOT", str(res_root))
    monkeypatch.setenv("ARTIFACTS_ROOT", str(art_root))
    monkeypatch.setenv("MLFLOW_TRACKING_URI", mlruns_uri)

    report = run_forecasting_benchmark(
        repo_root=tmp_path,
        dataset_version="pytest_ci_v1",
        fast_mode=True,
        mlflow_tracking_uri=mlruns_uri,
    )

    models = report["models"]
    model_names = {m["model_name"] for m in models}
    expected = {
        "SeasonalNaive_7d",
        "MovingAverage_28d",
        "ExponentialSmoothing_ETS",
        "HistGradientBoosting_Global",
        "XGBoost_Global",
        "LightGBM_Global",
        "LightGBM_L1_MedianBiased",
    }
    assert expected.issubset(model_names)

    # Verify identical evaluation sample counts (identical origins & horizons) across ALL compared models
    test_counts = {m["untouched_test_fixed_origin_metrics"]["count"] for m in models}
    val_counts = {m["validation_rolling_origin_multiday_metrics"]["count"] for m in models}
    assert len(test_counts) == 1 and next(iter(test_counts)) > 0
    assert len(val_counts) == 1 and next(iter(val_counts)) > 0

    # Verify real MLflow experiment & run metadata persistence
    mlflow.set_tracking_uri(mlruns_uri)
    for m in models:
        run = mlflow.get_run(m["mlflow_run_id"])
        assert run.data.tags["dataset_version"] == "pytest_ci_v1"
        assert "test_wape" in run.data.metrics
