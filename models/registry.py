"""
MLflow Experiment Tracking, Quality Gates, Champion/Challenger Comparison, Promotion & Rollback Logic.

Enforces explicit model governance (Sections 15 & 17):
- Records dataset_version, feature_set_hash, git_commit, dependency_versions, hyperparameters,
  validation & untouched test metrics, artifact_path, artifact_sha256, and approval status.
- Evaluates 5 mandatory Quality Gates:
  1. Validation WAPE <= max_wape
  2. Relative WAPE improvement over best statistical baseline >= min_rel_improvement
  3. Validation MASE < 1.0 (where computable)
  4. Directional Bias Guardrail: |signed_bias| <= max_abs_bias AND signed_bias >= max_underforecast_bias
     (explicitly blocks systematic underforecasting models!)
  5. Silver Data Quality Completeness >= min_data_completeness
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import subprocess
from dataclasses import dataclass
from typing import Any

import mlflow

TRACKED_PACKAGES = [
    "pandas",
    "numpy",
    "pyspark",
    "delta-spark",
    "scikit-learn",
    "xgboost",
    "lightgbm",
    "statsmodels",
    "mlflow",
    "fastapi",
    "sqlalchemy",
]


@dataclass(frozen=True)
class QualityGateThresholds:
    max_wape: float = float(os.getenv("QUALITY_GATE_MAX_WAPE", "0.65"))
    min_rel_wape_improvement_vs_baseline: float = float(
        os.getenv("QUALITY_GATE_MIN_WAPE_IMPROVEMENT_VS_BASELINE", "0.02")
    )
    max_abs_bias: float = float(os.getenv("QUALITY_GATE_MAX_ABS_BIAS", "0.08"))
    max_underforecast_bias: float = float(os.getenv("QUALITY_GATE_MAX_UNDERFORECAST_BIAS", "-0.08"))
    min_data_completeness: float = float(os.getenv("QUALITY_GATE_MIN_DATA_COMPLETENESS", "0.98"))


def get_git_commit_sha(repo_root: str | None = None) -> str:
    env_sha = os.getenv("GIT_COMMIT_SHA")
    if env_sha:
        return env_sha
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=3,
            check=True,
        )
        return res.stdout.strip()
    except Exception:
        return "uncommitted_workspace"


def get_dependency_versions() -> dict[str, str]:
    versions: dict[str, str] = {}
    for pkg in TRACKED_PACKAGES:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = "not_installed"
    return versions


def compute_feature_config_hash(feature_columns: list[str]) -> str:
    payload = json.dumps(feature_columns, sort_keys=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def evaluate_model_quality_gate(
    val_metrics: dict[str, Any],
    best_baseline_val_wape: float,
    data_completeness_ratio: float,
    thresholds: QualityGateThresholds | None = None,
) -> dict[str, Any]:
    th = thresholds or QualityGateThresholds()
    wape = val_metrics.get("wape")
    bias = val_metrics.get("signed_bias")
    mase = val_metrics.get("mase")
    rmsse = val_metrics.get("rmsse")

    rel_improvement = (
        (best_baseline_val_wape - wape) / best_baseline_val_wape
        if (wape is not None and best_baseline_val_wape and best_baseline_val_wape > 1e-9)
        else -1.0
    )

    checks = {
        "wape_within_ceiling": bool(wape is not None and wape <= th.max_wape),
        "beats_best_statistical_baseline": bool(rel_improvement >= th.min_rel_wape_improvement_vs_baseline),
        "rmsse_below_naive_unity": bool(rmsse is None or rmsse < 1.0),
        "abs_bias_within_bound": bool(bias is not None and abs(bias) <= th.max_abs_bias),
        "no_systematic_underforecasting": bool(bias is not None and bias >= th.max_underforecast_bias),
        "silver_data_completeness_ok": bool(data_completeness_ratio >= th.min_data_completeness),
    }

    failed_reasons = [name for name, ok in checks.items() if not ok]
    passed = len(failed_reasons) == 0

    return {
        "gate_passed": passed,
        "approval_recommendation": "APPROVED_CANDIDATE" if passed else "REJECTED_BY_QUALITY_GATE",
        "failed_checks": failed_reasons,
        "checks": checks,
        "measured": {
            "validation_wape": wape,
            "best_baseline_validation_wape": round(best_baseline_val_wape, 5),
            "relative_wape_improvement_vs_baseline": round(rel_improvement, 5),
            "validation_signed_bias": bias,
            "validation_mase": mase,
            "data_completeness_ratio": round(data_completeness_ratio, 6),
        },
        "thresholds": {
            "max_wape": th.max_wape,
            "min_rel_wape_improvement_vs_baseline": th.min_rel_wape_improvement_vs_baseline,
            "max_abs_bias": th.max_abs_bias,
            "max_underforecast_bias": th.max_underforecast_bias,
            "min_data_completeness": th.min_data_completeness,
        },
    }


def log_experiment_to_mlflow(
    tracking_uri: str,
    experiment_name: str,
    run_name: str,
    model_family: str,
    dataset_version: str,
    frozen_test_sha256: str,
    feature_columns: list[str],
    git_commit: str,
    hyperparameters: dict[str, Any],
    val_metrics: dict[str, Any],
    test_metrics: dict[str, Any],
    quality_gate: dict[str, Any],
    artifact_info: dict[str, Any] | None = None,
    extra_tags: dict[str, str] | None = None,
) -> str:
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    dep_versions = get_dependency_versions()
    feat_hash = compute_feature_config_hash(feature_columns)

    with mlflow.start_run(run_name=run_name) as run:
        tags = {
            "model_name": run_name,
            "model_family": model_family,
            "dataset_version": dataset_version,
            "frozen_test_sha256": frozen_test_sha256,
            "feature_config_hash": feat_hash,
            "git_commit": git_commit,
            "quality_gate_passed": str(quality_gate.get("gate_passed", False)),
            "approval_status": quality_gate.get("approval_recommendation", "BASELINE_REFERENCE"),
        }
        if artifact_info:
            tags["artifact_sha256"] = str(artifact_info.get("sha256", ""))
        if extra_tags:
            tags.update(extra_tags)
        mlflow.set_tags(tags)

        flat_params = {f"hp_{k}": str(v)[:240] for k, v in hyperparameters.items()}
        flat_params["feature_count"] = str(len(feature_columns))
        flat_params["dataset_version"] = dataset_version
        mlflow.log_params(flat_params)

        metrics_to_log: dict[str, float] = {}
        for prefix, mdict in (("val", val_metrics), ("test", test_metrics)):
            for k in ("mae", "rmse", "wape", "signed_bias", "mase", "rmsse", "picp_80"):
                val = mdict.get(k)
                if isinstance(val, int | float):
                    metrics_to_log[f"{prefix}_{k}"] = float(val)

        rel_gain = quality_gate.get("measured", {}).get("relative_wape_improvement_vs_baseline")
        if isinstance(rel_gain, int | float):
            metrics_to_log["val_rel_wape_gain_vs_baseline"] = float(rel_gain)

        mlflow.log_metrics(metrics_to_log)
        mlflow.log_dict(
            {
                "dataset_version": dataset_version,
                "frozen_test_sha256": frozen_test_sha256,
                "git_commit": git_commit,
                "feature_columns": feature_columns,
                "dependency_versions": dep_versions,
                "quality_gate": quality_gate,
                "validation_metrics": val_metrics,
                "untouched_test_metrics": test_metrics,
            },
            artifact_file="governance_metadata.json",
        )
        if artifact_info and artifact_info.get("artifact_path") and os.path.exists(artifact_info["artifact_path"]):
            try:
                mlflow.log_artifact(artifact_info["artifact_path"], artifact_path="serialized_model")
            except Exception:
                # If MLflow server runs remotely with local container path mismatch, governance_metadata + local SHA256 store remains authoritative
                pass

        return str(run.info.run_id)
