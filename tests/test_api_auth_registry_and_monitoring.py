"""
FastAPI Integration, RBAC Authorization, Fail-Closed Production Config, Registry Rollback, and Monitoring Tests.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import backend.app.db.session as db_session
from backend.app.core.config import Settings, get_settings
from backend.app.core.security import issue_jwt_token, rate_limiter
from backend.app.main import app
from backend.app.services.lifecycle_service import bootstrap_operational_db_from_results
from forecasting.backtest_runner import run_forecasting_benchmark
from models.ml_models import load_verified_artifact


def test_production_startup_security_fails_closed() -> None:
    bad_prod = Settings(app_env="production", enable_demo_auth=True, auth_mode="jwt_rbac")
    with pytest.raises(RuntimeError, match="ENABLE_DEMO_AUTH=true is forbidden"):
        bad_prod.validate_startup_security()

    bad_mode = Settings(app_env="production", enable_demo_auth=False, auth_mode="demo_header")
    with pytest.raises(RuntimeError, match="AUTH_MODE"):
        bad_mode.validate_startup_security()

    weak_secret = Settings(
        app_env="production",
        enable_demo_auth=False,
        auth_mode="jwt_rbac",
        jwt_secret_key="short",
        database_url="postgresql+psycopg://u:strong_unique_prod_pass_99@db:5432/prod",
    )
    with pytest.raises(RuntimeError, match="JWT_SECRET_KEY"):
        weak_secret.validate_startup_security()


def test_artifact_confinement_and_sha256_integrity(tmp_path: Path) -> None:
    allowed = tmp_path / "allowed_artifacts"
    allowed.mkdir()
    outside = tmp_path / "outside.pkl"
    outside.write_bytes(b"untrusted")

    with pytest.raises(PermissionError):
        load_verified_artifact(outside, expected_sha256="a" * 64, allowed_root=allowed)

    inside = allowed / "tampered.pkl"
    inside.write_bytes(b"corrupted_bytes")
    with pytest.raises(ValueError, match="SHA-256 integrity check failed"):
        load_verified_artifact(inside, expected_sha256="b" * 64, allowed_root=allowed)


def test_api_rbac_promotion_gate_rollback_and_monitoring(
    tmp_path: Path, ci_medallion_bundle, monkeypatch
) -> None:
    lh_root = ci_medallion_bundle["lakehouse_root"]
    res_root = tmp_path / "results_api"
    art_root = tmp_path / "artifacts_api"
    db_url = f"sqlite:///{(tmp_path / 'api_test.db').as_posix()}"
    mlruns_uri = f"file://{(tmp_path / 'mlruns_api').resolve().as_posix()}"

    monkeypatch.setenv("LAKEHOUSE_ROOT", str(lh_root))
    monkeypatch.setenv("RESULTS_ROOT", str(res_root))
    monkeypatch.setenv("ARTIFACTS_ROOT", str(art_root))
    monkeypatch.setenv("DATABASE_URL", db_url)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", mlruns_uri)
    monkeypatch.setenv("APP_ENV", "test")
    monkeypatch.setenv("ENABLE_DEMO_AUTH", "true")

    get_settings.cache_clear()
    rate_limiter.reset()
    db_session.reset_engine(db_url)
    db_session.Base.metadata.create_all(bind=db_session.engine)

    run_forecasting_benchmark(repo_root=tmp_path, dataset_version="pytest_ci_v1", fast_mode=True)
    with db_session.SessionLocal() as db:
        bootstrap_operational_db_from_results(db, tmp_path)

    client = TestClient(app)

    # Liveness & readiness
    assert client.get("/health/live").status_code == 200
    assert client.get("/health/ready").status_code == 200

    # JWT Bearer authentication works end-to-end
    viewer_jwt = issue_jwt_token("jwt_viewer_user", "viewer")
    me_resp = client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {viewer_jwt}"})
    assert me_resp.status_code == 200
    assert me_resp.json()["role"] == "viewer"

    # Path traversal / invalid dataset_mode rejected with structured 422
    bad_ingest = client.post(
        "/api/v1/datasets/ingest",
        headers={"X-Demo-Role": "administrator"},
        json={"dataset_mode": "../../etc/passwd"},
    )
    assert bad_ingest.status_code == 422

    # RBAC denials: viewer cannot trigger training (403) or promote models (403)
    assert (
        client.post(
            "/api/v1/training/jobs",
            headers={"Authorization": f"Bearer {viewer_jwt}"},
            json={"fast_mode": True},
        ).status_code
        == 403
    )

    reg = client.get("/api/v1/models/registry", headers={"X-Demo-Role": "viewer"}).json()
    initial_champ = next(m for m in reg["models"] if m["is_production_default"])
    rejected_candidates = [
        m for m in reg["models"] if not m["quality_gate_passed"] and m["model_family"] != "statistical_baseline"
    ]
    approved_challengers = [
        m for m in reg["models"] if m["quality_gate_passed"] and m["id"] != initial_champ["id"]
    ]

    # Rejected model cannot be promoted even by authorized model_reviewer (HTTP 409)
    if rejected_candidates:
        rej_resp = client.post(
            "/api/v1/models/promote",
            headers={"X-Demo-Role": "model_reviewer"},
            json={"model_version_id": rejected_candidates[0]["id"], "reason": "Try promoting rejected model"},
        )
        assert rej_resp.status_code == 409
        assert rej_resp.json()["error_code"] == "MODEL_QUALITY_GATE_FAILED"

    # If an approved challenger exists, promote it and roll back cleanly to initial_champ
    if approved_challengers:
        challenger = approved_challengers[0]
        p_ok = client.post(
            "/api/v1/models/promote",
            headers={"X-Demo-Role": "model_reviewer"},
            json={"model_version_id": challenger["id"], "reason": "Promote approved challenger for test"},
        )
        assert p_ok.status_code == 200
        assert p_ok.json()["new_champion_id"] == challenger["id"]

        rb_ok = client.post(
            "/api/v1/models/rollback",
            headers={"X-Demo-Role": "model_reviewer"},
            json={"reason": "Rollback verification to previous champion"},
        )
        assert rb_ok.status_code == 200
        assert rb_ok.json()["restored_champion_id"] == initial_champ["id"]

    # Monitoring explicitly reports AWAITING_ACTUALS when actuals have not arrived
    mon_future = client.get(
        "/api/v1/monitoring/summary?simulate_unarrived_actuals=true",
        headers={"X-Demo-Role": "viewer"},
    )
    assert mon_future.status_code == 200
    assert mon_future.json()["performance_monitoring"]["status"] == "AWAITING_ACTUALS"
    assert mon_future.json()["retraining_policy"]["auto_promote_allowed"] is False
