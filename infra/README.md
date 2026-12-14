# Cloud Infrastructure & Databricks Integration Guide (`infra/`)

> **Classification Disclosure**: All cloud templates in `infra/azure/` and `infra/databricks/` are **Proposed / Ready-for-Authorized-Cloud Infrastructure**. In compliance with engineering governance rules, **no paid Azure resources were provisioned**, and local single-node PySpark `3.5.3` + Delta Lake `3.2.1` execution is never described as an active Azure Databricks deployment.

---

## 1. Azure Container Apps Deployment (`infra/azure/container-apps.bicep`)
- **Secrets Management**: Injects `DATABASE_URL` and `JWT_SECRET_KEY` through Container Apps secrets (backed by Azure Key Vault Managed Identity in enterprise environments).
- **Production Fail-Closed Enforcement**: Passes `APP_ENV=production`, `AUTH_MODE=jwt_rbac`, and `ENABLE_DEMO_AUTH=false`. Any regression to insecure demo authentication causes container startup failure prior to traffic cutover.
- **Database Connectivity**: Connects to Azure Database for PostgreSQL Flexible Server over TLS (`sslmode=require`) using SQLAlchemy connection pre-ping and Alembic schema migrations.
- **Observability**: Routes OpenTelemetry spans and structured logs to Azure Monitor / Application Insights + Log Analytics.
- **Revision & Model Rollback**:
  1. *Application Rollback*: `activeRevisionsMode: 'Multiple'` allows instant traffic shift back to the prior immutable Git-SHA container revision (`az containerapp ingress traffic set`).
  2. *Model Rollback*: `POST /api/v1/models/rollback` switches `is_production_default` back to the prior quality-gate-approved `ModelVersionRecord` in PostgreSQL without redeployment.

## 2. Azure Databricks Integration (`infra/databricks/medallion_job.json`)
- Because `pipelines/bronze_ingestion.py`, `pipelines/silver_validation.py`, and `features/gold_features.py` are written against standard **PySpark DataFrame + DeltaTable (`delta.tables.DeltaTable`)** APIs, migrating from local `LAKEHOUSE_ROOT=/app/data/lakehouse` to Azure Databricks Runtime `15.4 LTS` requires only pointing `LAKEHOUSE_ROOT` to an ADLS Gen2 / Unity Catalog volume path (`abfss://lakehouse@<storage>.dfs.core.windows.net/`) and `MLFLOW_TRACKING_URI=databricks://`.
