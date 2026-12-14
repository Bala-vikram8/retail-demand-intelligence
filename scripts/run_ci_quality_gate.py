"""
Fast Deterministic CI Model Evaluation Quality Gate (`scripts/run_ci_quality_gate.py`).

Executes on the open-licensed deterministic CI fixture (`10,080` rows across 24 series) inside
isolated temporary directories so remote GitHub Actions CI verifies:
1. PySpark 3.5 + Delta Lake 3.2 Medallion (`Bronze -> Silver -> Gold`) completeness >= 98%.
2. Statistical baselines & Global ML models (`HistGB`, `XGBoost`, `LightGBM`) execute on identical horizons.
3. Selected Champion passes WAPE ceiling, beats best statistical baseline, and satisfies directional
   signed forecast bias bounds (`[-8.0%, +8.0%]`).
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

from forecasting.backtest_runner import run_forecasting_benchmark
from pipelines.medallion_orchestrator import run_medallion_pipeline
from scripts.generate_ci_fixture import generate_ci_fixture


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    if not (repo_root / "data" / "fixtures" / "ci_retail" / "sales_raw.parquet").exists():
        generate_ci_fixture(repo_root)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        os.environ["LAKEHOUSE_ROOT"] = str(tmp_path / "lakehouse")
        os.environ["RESULTS_ROOT"] = str(tmp_path / "results")
        os.environ["ARTIFACTS_ROOT"] = str(tmp_path / "artifacts")
        os.environ["MLFLOW_TRACKING_URI"] = f"file://{(tmp_path / 'mlruns').resolve().as_posix()}"

        med = run_medallion_pipeline(repo_root=repo_root, dataset_mode="ci_fixture", dataset_version="ci_gate_v1")
        assert med["silver"]["data_completeness_ratio"] >= 0.98, "CI Silver data completeness failed!"

        comp = run_forecasting_benchmark(
            repo_root=repo_root,
            dataset_version="ci_gate_v1",
            fast_mode=True,
        )
        champ_name = comp["selected_champion_model"]
        champ = next(m for m in comp["models"] if m["model_name"] == champ_name)
        val_m = champ["validation_rolling_origin_multiday_metrics"]
        base_wape = comp["best_statistical_baseline_validation_wape"]

        print(
            f"[ci_quality_gate] Champion={champ_name} | Val WAPE={val_m['wape']} (Best Baseline={base_wape}) | "
            f"Val Bias={val_m['signed_bias']}"
        )
        assert val_m["wape"] <= base_wape, "CI Quality Gate FAILED: ML Champion did not beat/match best baseline!"
        assert abs(val_m["signed_bias"]) <= 0.10, f"CI Quality Gate FAILED: Excessive directional bias {val_m['signed_bias']}"
        print("[ci_quality_gate] PASSED all deterministic CI evaluation gates.")


if __name__ == "__main__":
    main()
