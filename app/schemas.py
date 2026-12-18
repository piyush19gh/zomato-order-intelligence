from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Weather = Literal["clear", "rain", "heavy_rain"]
PaymentMode = Literal["card", "cod", "upi", "wallet"]
City = Literal["Bengaluru", "Delhi", "Hyderabad", "Mumbai", "Pune"]

# Raw request fields accepted by the predictive endpoints. This mirrors the
# order-time inputs consumed by src.features.build_features(); engineered
# features (hour, is_peak_hour, cyclical hour, restaurant_freq,
# distance_x_rain, distance_band, joined restaurant attributes) are created
# inside the frozen saved pipelines and are not accepted as request inputs.
RAW_PREDICTION_FIELDS = [
    "order_ts",
    "city",
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "weather",
    "payment_mode",
    "promo_used",
    "restaurant_id",
]

# Leakage/target/audit fields are explicitly rejected when present.
FORBIDDEN_FIELDS = {
    "delivery_time_min": "target/leakage field (ETA label) is not an input",
    "cancelled": "target/leakage field (cancellation label) is not an input",
    "refund_issued": "post-outcome leakage field is not an input",
    "is_value_outlier": "audit flag is not a production model input",
}


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    order_ts: datetime = Field(..., description="Order timestamp; must be parseable as a datetime.")
    city: City
    items: int = Field(..., ge=1, le=100)
    order_value_inr: float = Field(..., gt=0, le=100000, allow_inf_nan=False)
    distance_km: float = Field(..., gt=0, le=100, allow_inf_nan=False)
    prep_time_min: float | None = Field(default=None, ge=0, le=240, allow_inf_nan=False)
    rider_load: float | None = Field(default=None, ge=0, le=100, allow_inf_nan=False)
    weather: Weather
    payment_mode: PaymentMode
    promo_used: int = Field(..., ge=0, le=1)
    restaurant_id: int = Field(..., ge=1)

    @model_validator(mode="before")
    @classmethod
    def reject_forbidden_fields(cls, data: Any) -> Any:
        if isinstance(data, dict):
            present = [k for k in FORBIDDEN_FIELDS if k in data]
            if present:
                details = "; ".join(f"{k}: {FORBIDDEN_FIELDS[k]}" for k in present)
                raise ValueError(f"Forbidden field(s): {details}")
        return data

    @field_validator("order_ts")
    @classmethod
    def validate_order_ts(cls, value: datetime) -> datetime:
        # Pydantic parses ISO-like datetimes; reject clearly invalid years.
        if value.year < 2000 or value.year > 2100:
            raise ValueError("order_ts year must be between 2000 and 2100")
        return value

    def to_model_row(self) -> dict[str, Any]:
        # Keep field names exactly as build_features expects.
        return self.model_dump(mode="python")


class ETAResponse(BaseModel):
    eta_minutes: float
    model_version: str


class CancelRiskResponse(BaseModel):
    cancel_probability: float
    flag: int = Field(..., ge=0, le=1, description="Binary cancellation flag (1 when probability >= threshold, else 0).")
    threshold: float
    model_version: str


class SupportAskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    question: str = Field(..., min_length=1, max_length=1000)

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("question must not be empty")
        return cleaned


class SupportAskResponse(BaseModel):
    answer: str | None
    refused: bool
    sources: list[dict[str, Any]]
    guardrail_decisions: dict[str, Any]
