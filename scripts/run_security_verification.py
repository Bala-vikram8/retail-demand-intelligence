"""
Automated 12-Control Security, RBAC, Artifact Integrity & Governance Verification Script.

Persists verifiable results to `results/security_verification.json`.
"""

from __future__ import annotations

import json
import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

import backend.app.db.session as db_session
from backend.app.core.config import Settings, get_settings
from backend.app.core.security import issue_jwt_token, rate_limiter
from backend.app.main import app
from backend.app.services.lifecycle_service import bootstrap_operational_db_from_results
from models.ml_models import load_verified_artifact


def run_security_verification(repo_root: Path) -> dict[str, Any]:
    results_root = Path(os.getenv("RESULTS_ROOT", str(repo_root / "results")))
    controls: list[dict[str, Any]] = []

    def record(ctrl_id: str, title: str, passed: bool, evidence: dict[str, Any]) -> None:
        controls.append(
            {
                "control_id": ctrl_id,
                "title": title,
                "passed": bool(passed),
                "evidence": evidence,
            }
        )

    # 1. Production fail-closed startup rejects ENABLE_DEMO_AUTH=true
    c1_ok = False
    try:
        Settings(app_env="production", enable_demo_auth=True, auth_mode="jwt_rbac").validate_startup_security()
    except RuntimeError as exc:
        c1_ok = "ENABLE_DEMO_AUTH=true is forbidden" in str(exc)
    record("SEC-01", "Production startup fails closed when demo authentication is enabled", c1_ok, {"blocked": c1_ok})

    # 2. Production fail-closed startup rejects weak/default JWT secret
    c2_ok = False
    try:
        Settings(
            app_env="production",
            enable_demo_auth=False,
            auth_mode="jwt_rbac",
            jwt_secret_key="replace-me",
            database_url="postgresql+psycopg://u:strong_unique_prod_secret_99@db:5432/prod",
        ).validate_startup_security()
    except RuntimeError as exc:
        c2_ok = "JWT_SECRET_KEY" in str(exc)
    record("SEC-02", "Production startup rejects placeholder or short JWT secrets", c2_ok, {"blocked": c2_ok})

    # 3. Production fail-closed startup rejects default DB credentials
    c3_ok = False
    try:
        Settings(
            app_env="production",
            enable_demo_auth=False,
            auth_mode="jwt_rbac",
            jwt_secret_key="x" * 48,
            database_url="postgresql+psycopg://rdi_app:rdi_local_dev_password_change_me@postgres:5432/retail_demand",
        ).validate_startup_security()
    except RuntimeError as exc:
        c3_ok = "DATABASE_URL" in str(exc)
    record("SEC-03", "Production startup rejects default placeholder database passwords", c3_ok, {"blocked": c3_ok})

    # 4 & 5. Model artifact path confinement & pre-deserialization SHA-256 verification
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        allowed = td_path / "allowed"
        allowed.mkdir()
        outside = td_path / "escape.pkl"
        outside.write_bytes(b"payload")

        c4_ok = False
        try:
            load_verified_artifact(outside, expected_sha256="0" * 64, allowed_root=allowed)
        except PermissionError:
            c4_ok = True
        record("SEC-04", "Model artifact loader blocks path traversal outside ARTIFACTS_ROOT", c4_ok, {"confined": c4_ok})

        inside = allowed / "corrupt.pkl"
        inside.write_bytes(b"untrusted_binary")
        c5_ok = False
        try:
            load_verified_artifact(inside, expected_sha256="f" * 64, allowed_root=allowed)
        except ValueError as exc:
            c5_ok = "SHA-256 integrity check failed" in str(exc)
        record(
            "SEC-05",
            "Model artifact loader verifies cryptographic SHA-256 before deserialization",
            c5_ok,
            {"sha256_checked_pre_load": c5_ok},
        )

    # 6-12. Live API RBAC, JWT validation, input validation, rate limiting, quality gate enforcement & audit trail
    orig_db = os.environ.get("DATABASE_URL")
    with tempfile.TemporaryDirectory() as tmp_db_dir:
        sec_db_url = f"sqlite:///{(Path(tmp_db_dir) / 'sec_verify.db').as_posix()}"
        os.environ["DATABASE_URL"] = sec_db_url
        get_settings.cache_clear()
        rate_limiter.reset()
        db_session.reset_engine(sec_db_url)
        db_session.Base.metadata.create_all(bind=db_session.engine)
        with db_session.SessionLocal() as db:
            bootstrap_operational_db_from_results(db, repo_root)

        client = TestClient(app)

        # 6. Tampered JWT signature rejected with HTTP 401
        valid_token = issue_jwt_token("sec_tester", "administrator")
        tampered_token = valid_token[:-4] + "ZZZZ"
        r_bad_jwt = client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {tampered_token}"})
        record(
            "SEC-06",
            "Tampered JWT bearer tokens are rejected with HTTP 401",
            r_bad_jwt.status_code == 401,
            {"http_status": r_bad_jwt.status_code},
        )

        # 7. Viewer denied forecast generation & inventory simulation (HTTP 403)
        r_v_fc = client.post("/api/v1/forecasts/generate", headers={"X-Demo-Role": "viewer"}, json={"horizon_days": 7})
        r_v_sim = client.post("/api/v1/inventory/simulate", headers={"X-Demo-Role": "viewer"}, json={"lead_time_days": 5})
        record(
            "SEC-07",
            "Viewer role restricted from triggering batch forecasts or inventory simulations",
            r_v_fc.status_code == 403 and r_v_sim.status_code == 403,
            {"forecast_status": r_v_fc.status_code, "simulate_status": r_v_sim.status_code},
        )

        # 8. Analyst denied model promotion, rollback, and training configuration changes (HTTP 403)
        r_a_tr = client.post("/api/v1/training/jobs", headers={"X-Demo-Role": "analyst"}, json={"fast_mode": True})
        r_a_pr = client.post(
            "/api/v1/models/promote",
            headers={"X-Demo-Role": "analyst"},
            json={"model_version_id": "any_id", "reason": "Unauthorized analyst promotion attempt"},
        )
        record(
            "SEC-08",
            "Analyst role restricted from model promotion and training job creation",
            r_a_tr.status_code == 403 and r_a_pr.status_code == 403,
            {"training_status": r_a_tr.status_code, "promote_status": r_a_pr.status_code},
        )

        # 9. Model Reviewer allowed promotion/rollback governance but denied raw dataset ingestion/training (HTTP 403)
        r_mr_ing = client.post(
            "/api/v1/datasets/ingest",
            headers={"X-Demo-Role": "model_reviewer"},
            json={"dataset_mode": "ci_fixture"},
        )
        record(
            "SEC-09",
            "Model Reviewer isolated from raw dataset ingestion & training admin endpoints",
            r_mr_ing.status_code == 403,
            {"ingest_status": r_mr_ing.status_code},
        )

        # 10. Arbitrary filesystem path / injection in ingestion & forecast endpoints rejected (HTTP 422)
        r_path_inj = client.post(
            "/api/v1/datasets/ingest",
            headers={"X-Demo-Role": "administrator"},
            json={"dataset_mode": "/etc/shadow"},
        )
        r_sql_pattern = client.post(
            "/api/v1/forecasts/generate",
            headers={"X-Demo-Role": "analyst"},
            json={"store_id": "CA_1'; DROP TABLE--"},
        )
        record(
            "SEC-10",
            "Strict input allowlists and regex patterns block path traversal and injection payloads",
            r_path_inj.status_code == 422 and r_sql_pattern.status_code == 422,
            {"ingest_validation": r_path_inj.status_code, "store_regex_validation": r_sql_pattern.status_code},
        )

        # 11. Quality-gate-rejected model blocked from becoming production default via direct API call (HTTP 409)
        reg = client.get("/api/v1/models/registry", headers={"X-Demo-Role": "viewer"}).json()
        rejected = [m for m in reg["models"] if not m["quality_gate_passed"]]
        r_gate_blk = client.post(
            "/api/v1/models/promote",
            headers={"X-Demo-Role": "administrator"},
            json={"model_version_id": rejected[0]["id"], "reason": "Admin testing non-bypassable quality gate"},
        )
        record(
            "SEC-11",
            "Quality-gate-rejected models cannot become production champion even via Administrator API call",
            r_gate_blk.status_code == 409,
            {"http_status": r_gate_blk.status_code, "error_code": r_gate_blk.json().get("error_code")},
        )

        # 12. Sliding-window rate limiting & immutable RBAC audit log persistence
        sys_m = client.get("/api/v1/system/metrics", headers={"X-Demo-Role": "viewer"}).json()
        denied_audits = [a for a in sys_m["recent_audit_events"] if a["outcome"] == "DENIED"]

        os.environ["API_RATE_LIMIT_PER_MINUTE"] = "3"
        get_settings.cache_clear()
        rate_limiter.reset()
        statuses = [
            client.get("/api/v1/auth/me", headers={"X-Demo-Role": "viewer", "X-Demo-User": "burst_client"}).status_code
            for _ in range(5)
        ]
        os.environ.pop("API_RATE_LIMIT_PER_MINUTE", None)
        get_settings.cache_clear()
        rate_limiter.reset()

        record(
            "SEC-12",
            "Rate limiter enforces HTTP 429 on request bursts and audit trail records DENIED governance events",
            429 in statuses and len(denied_audits) >= 4,
            {"rate_limit_statuses": statuses, "denied_audit_events_recorded": len(denied_audits)},
        )

    if orig_db is not None:
        os.environ["DATABASE_URL"] = orig_db
    else:
        os.environ.pop("DATABASE_URL", None)
    get_settings.cache_clear()
    db_session.reset_engine()

    all_passed = all(c["passed"] for c in controls)
    summary = {
        "verified_at_utc": datetime.now(UTC).isoformat(),
        "total_controls": len(controls),
        "passed_controls": sum(1 for c in controls if c["passed"]),
        "all_controls_passed": all_passed,
        "controls": controls,
    }
    results_root.mkdir(parents=True, exist_ok=True)
    (results_root / "security_verification.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[security_verification] {summary['passed_controls']}/{summary['total_controls']} controls passed.")
    if not all_passed:
        raise SystemExit(1)
    return summary


if __name__ == "__main__":
    run_security_verification(Path(__file__).resolve().parents[1])
