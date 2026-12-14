"""
Typed Pydantic v2 Request and Response Contracts for FastAPI Endpoints.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class StructuredErrorResponse(BaseModel):
    error_code: str
    message: str
    correlation_id: str | None = None
    details: dict[str, Any] | None = None


class TokenRequest(BaseModel):
    username: str = Field(..., min_length=2, max_length=80)
    role: Literal["viewer", "analyst", "model_reviewer", "administrator"] = "viewer"


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    username: str
    role: str
    expires_in_minutes: int


class DatasetIngestionRequest(BaseModel):
    dataset_mode: Literal["m5_local", "ci_fixture"] = "m5_local"
    dataset_version: str | None = Field(default=None, max_length=100, pattern=r"^[A-Za-z0-9_.\-]+$")
    idempotency_key: str | None = Field(default=None, max_length=128)


class FeatureGenerationRequest(BaseModel):
    dataset_mode: Literal["m5_local", "ci_fixture"] = "m5_local"
    dataset_version: str | None = Field(default=None, max_length=100, pattern=r"^[A-Za-z0-9_.\-]+$")
    include_schema_evolution_col: bool = False
    idempotency_key: str | None = Field(default=None, max_length=128)


class TrainingJobRequest(BaseModel):
    dataset_version: str | None = Field(default=None, max_length=100, pattern=r"^[A-Za-z0-9_.\-]+$")
    fast_mode: bool = False
    idempotency_key: str | None = Field(default=None, max_length=128)


class ForecastGenerationRequest(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    model_version_id: str | None = Field(default=None, max_length=64)
    forecast_origin: str | None = Field(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$")
    horizon_days: int = Field(default=28, ge=1, le=28)
    store_id: str | None = Field(default=None, max_length=32, pattern=r"^[A-Za-z0-9_]+$")
    item_id: str | None = Field(default=None, max_length=80, pattern=r"^[A-Za-z0-9_]+$")
    include_realized_actuals: bool = True
    future_promo_known_at_origin: bool = True
    idempotency_key: str | None = Field(default=None, max_length=128)


class ModelPromotionRequest(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    model_version_id: str = Field(..., min_length=3, max_length=64)
    reason: str = Field(..., min_length=5, max_length=500)


class ModelRollbackRequest(BaseModel):
    target_model_version_id: str | None = Field(
        default=None,
        max_length=64,
        description="Optional explicit prior approved version ID; defaults to most recent prior approved champion.",
    )
    reason: str = Field(..., min_length=5, max_length=500)


class InventorySimulationRequest(BaseModel):
    lead_time_days: int = Field(default=5, ge=1, le=30)
    review_period_days: int = Field(default=7, ge=1, le=28)
    starting_inventory_days_of_supply: float = Field(default=7.0, ge=0.0, le=60.0)
    target_cycle_service_level_z: float = Field(default=1.645, ge=0.5, le=3.1)
    unit_holding_cost_per_day: float = Field(default=0.12, gt=0.0, le=50.0)
    unit_shortage_penalty_per_unit: float = Field(default=2.16, gt=0.0, le=500.0)
    fixed_order_cost: float = Field(default=12.0, ge=0.0, le=1000.0)
    demand_shock_cv: float = Field(default=0.10, ge=0.0, le=1.0)
    monte_carlo_scenarios: int = Field(default=5, ge=1, le=25)
    random_seed: int = Field(default=42, ge=0, le=999999)
    run_sensitivity_grid: bool = False
    store_id: str | None = Field(default=None, max_length=32)
    cat_id: str | None = Field(default=None, max_length=32)


class JobAcceptedResponse(BaseModel):
    job_id: str
    job_type: str
    status: str
    idempotent_replay: bool = False
    message: str
