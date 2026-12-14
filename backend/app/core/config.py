"""
Application Configuration & Production Fail-Closed Startup Security Validator.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_env: str = "development"  # development | test | production
    app_name: str = "enterprise-retail-demand-intelligence"
    log_level: str = "INFO"

    # Security & RBAC
    auth_mode: str = "demo_header"  # demo_header | jwt_rbac
    enable_demo_auth: bool = True
    jwt_secret_key: str = "dev-only-jwt-secret-key-at-least-32-bytes-long"
    jwt_algorithm: str = "HS256"
    jwt_access_token_expire_minutes: int = 60
    api_rate_limit_per_minute: int = 240

    # Database
    database_url: str = "postgresql+psycopg://rdi_app:rdi_local_dev_password_change_me@postgres:5432/retail_demand"

    # Paths & Dataset
    dataset_mode: str = "m5_local"
    repo_root: str = str(Path(__file__).resolve().parents[3])
    lakehouse_root: str = str(Path(__file__).resolve().parents[3] / "data" / "lakehouse")
    artifacts_root: str = str(Path(__file__).resolve().parents[3] / "artifacts")
    results_root: str = str(Path(__file__).resolve().parents[3] / "results")

    # MLflow
    mlflow_tracking_uri: str = "http://mlflow:5000"
    mlflow_experiment_name: str = "enterprise-retail-demand-forecasting"

    # Quality Gates
    quality_gate_max_wape: float = 0.65
    quality_gate_min_wape_improvement_vs_baseline: float = 0.02
    quality_gate_max_abs_bias: float = 0.08
    quality_gate_max_underforecast_bias: float = -0.08
    quality_gate_min_data_completeness: float = 0.98

    # OpenTelemetry
    otel_service_name: str = "retail-demand-backend"
    otel_exporter_otlp_endpoint: str = ""
    otel_traces_enabled: bool = True

    def validate_startup_security(self) -> None:
        """
        Enforces fail-closed startup validation in production environments (Section 21 / TM-01).
        """
        env = self.app_env.strip().lower()
        if env == "production":
            if self.enable_demo_auth:
                raise RuntimeError(
                    "FATAL SECURITY CONFIGURATION: ENABLE_DEMO_AUTH=true is forbidden when APP_ENV=production."
                )
            if self.auth_mode != "jwt_rbac":
                raise RuntimeError(
                    f"FATAL SECURITY CONFIGURATION: AUTH_MODE='{self.auth_mode}' is invalid in production; must be 'jwt_rbac'."
                )
            if (
                len(self.jwt_secret_key) < 32
                or self.jwt_secret_key.startswith("replace-")
                or self.jwt_secret_key.startswith("dev-only-")
            ):
                raise RuntimeError(
                    "FATAL SECURITY CONFIGURATION: Weak or placeholder JWT_SECRET_KEY detected in production."
                )
            if "change_me" in self.database_url:
                raise RuntimeError(
                    "FATAL SECURITY CONFIGURATION: Default placeholder database password detected in production DATABASE_URL."
                )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
