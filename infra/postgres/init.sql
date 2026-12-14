-- Enterprise Retail Demand Intelligence PostgreSQL Bootstrap
-- Isolates MLflow tracking metadata DB from the operational application DB (`retail_demand`).
CREATE DATABASE mlflow_tracking;
SELECT 'PostgreSQL 16 initialized retail_demand and mlflow_tracking databases' AS bootstrap_status;
