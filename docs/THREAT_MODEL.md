# Threat Model & Security Controls (`docs/THREAT_MODEL.md`)

## 1. System Trust Boundaries
1. **External Client / Browser Boundary**: Next.js operations dashboard and API callers interacting with FastAPI (`:8000`) over HTTP/HTTPS.
2. **Application & Worker Boundary**: FastAPI API service, asynchronous background worker, PostgreSQL 16 relational store, and MLflow tracking/registry service (`:5000`).
3. **Storage & Serialization Boundary**: Local/mounted Delta Lakehouse tables (`data/lakehouse/`), MLflow artifact directory (`/mlflow/artifacts`), and dataset landing zones (`data/raw/`).

---

## 2. STRIDE Threat Analysis & Implemented Mitigations

| Threat ID | STRIDE Category | Attack Vector / Risk | Concrete Mitigation Implemented | Verification Test |
|---|---|---|---|---|
| **TM-01** | **Spoofing / Elevation of Privilege** | Demo persona header (`X-Demo-Role`) left enabled in production allowing unauthenticated callers to impersonate `administrator`. | Startup configuration validator (`backend/app/core/config.py`) **fails closed** (`RuntimeError`) when `APP_ENV == "production"` if `ENABLE_DEMO_AUTH=true`, `AUTH_MODE != "jwt_rbac"`, or `JWT_SECRET_KEY` is default or `< 32` bytes. | `tests/test_auth_and_security.py::test_production_startup_rejects_demo_auth` |
| **TM-02** | **Elevation of Privilege** | `viewer` or `analyst` triggers model promotion, rollback, or training hyperparameter override via direct REST call. | Endpoint-level RBAC dependency (`require_roles(...)`): `viewer` (read-only), `analyst` (forecast & simulation jobs), `model_reviewer` (promotion & rollback), `administrator` (ingestion, training config, system admin). | `tests/test_auth_and_security.py::test_rbac_role_matrix` |
| **TM-03** | **Tampering / Arbitrary Code Execution** | Attacker supplies a crafted path or tampered pickle/joblib artifact URI during model promotion or batch inference (`unsafe deserialization`). | 1) API never accepts arbitrary file paths for model loading — models load strictly by registered `model_version_id` stored in PostgreSQL. 2) Artifact root confinement (`Path.resolve().is_relative_to(ARTIFACTS_ROOT)`). 3) Mandatory **SHA-256 checksum verification** against the digest recorded at training time before deserializing any model binary. | `tests/test_auth_and_security.py::test_tampered_artifact_blocked` |
| **TM-04** | **Integrity / Governance Bypass** | Biased or degraded challenger model promoted directly to `CHAMPION` via uncontrolled API call bypassing quality gates. | `promote_model()` re-verifies server-side quality gate status (`gate_passed == True`, `wape <= threshold`, `signed_bias >= -0.08`, baseline improvement satisfied). Rejected models raise `HTTP 409 Conflict` (`QUALITY_GATE_FAILED`) and log a blocked audit event. | `tests/test_registry_and_rollback.py::test_rejected_model_cannot_promote`, Failure Experiments #12 & #13 |
| **TM-05** | **Path Traversal / Unsafe Ingestion** | Ingestion endpoint given `../../etc/passwd` or arbitrary host path as dataset source. | Ingestion API accepts only enumerated `dataset_source` identifiers (`m5_local`, `ci_fixture`), never raw filesystem paths or arbitrary file uploads. | `tests/test_auth_and_security.py::test_ingestion_rejects_arbitrary_paths` |
| **TM-06** | **Repudiation** | Dispute over who promoted, rolled back, or rejected a production demand forecasting model. | Append-only `audit_events` and `model_promotions` PostgreSQL tables recording actor identity, role, timestamp, previous champion, new champion, gate evaluation snapshot, and reason. | `tests/test_registry_and_rollback.py::test_promotion_and_rollback_audit_trail` |
| **TM-07** | **Denial of Service** | Synchronous training or large batch forecast requests exhaust FastAPI worker threads, or rapid request bursts saturate endpoints. | 1) Long-running training & batch inference run asynchronously via PostgreSQL-backed `background_jobs` + dedicated `worker` container (`HTTP 202`). 2) Sliding-window per-client rate limiter middleware (`HTTP 429 Too Many Requests`). | `tests/test_auth_and_security.py::test_rate_limiting_enforced` |
| **TM-08** | **Information Disclosure** | Stack traces, database connection strings, or credentials leaked in HTTP 500 responses or Git commits. | Global FastAPI exception handlers return structured JSON error envelopes (`error_code`, `message`, `correlation_id`) without internal tracebacks or DSNs; `.gitignore` and sanitized ZIP checks strip `.env` and credentials. | `scripts/run_security_verification.py` |

---

## 3. Residual Security Limitations
- Local development uses symmetric `HS256` JWTs (or header-based persona switching when `APP_ENV=development` and `ENABLE_DEMO_AUTH=true`). Enterprise cloud deployment on Azure Container Apps should bind `AUTH_MODE=jwt_rbac` to asymmetric OIDC/JWKS tokens issued by Microsoft Entra ID and pull database/storage secrets from Azure Key Vault via Managed Identity (`infra/azure/container-apps.bicep`).
- Model artifacts serialized via MLflow/joblib remain protected by filesystem confinement and pre-load SHA-256 verification; full cryptographic code-signing (e.g., Sigstore / KMS HMAC over artifact blobs) is recommended for multi-tenant cloud registries.
