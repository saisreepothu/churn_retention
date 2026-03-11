from __future__ import annotations

from datetime import date, datetime
from typing import Any

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    app: str


class DataGenerateRequest(BaseModel):
    n_customers: int = Field(default=8000, ge=1000)
    start_date: date = date(2023, 1, 1)
    end_date: date = date(2026, 1, 1)
    target_churn_rate: float = Field(default=0.22, ge=0.05, le=0.8)
    noise_level: float = Field(default=0.08, ge=0.0, le=0.5)
    missingness_rate: float = Field(default=0.03, ge=0.0, le=0.3)
    duplicate_rate: float = Field(default=0.01, ge=0.0, le=0.2)
    random_seed: int = 42


class DataGenerateResponse(BaseModel):
    status: str
    generated_tables: dict[str, int]
    raw_data_path: str


class TrainRequest(BaseModel):
    random_seed: int = 42


class TrainResponse(BaseModel):
    status: str
    winner_threshold: float
    metrics: dict[str, float]


class CustomerPredictRequest(BaseModel):
    customer_id: str


class BatchPredictRequest(BaseModel):
    customer_ids: list[str] | None = None
    top_n: int = 200


class PredictionItem(BaseModel):
    customer_id: str
    churn_probability: float
    predicted_churn: int
    churn_risk_band: str


class BatchPredictResponse(BaseModel):
    predictions: list[PredictionItem]


class SegmentSummaryItem(BaseModel):
    segment_name: str
    customers: int
    avg_monetary: float
    avg_churn: float
    avg_revenue_at_risk: float
    avg_engagement: float
    interpretation: str


class CustomerDetailResponse(BaseModel):
    customer_id: str
    segment_name: str | None
    churn_probability: float | None
    churn_risk_band: str | None
    features: dict[str, Any]
    explanation: dict[str, Any] | None = None


class RetentionResponse(BaseModel):
    customer_id: str
    action: str
    reason: str
    priority: str
    expected_business_impact: float
    rule_trace: dict[str, Any]


class ModelMetricsResponse(BaseModel):
    metrics: dict[str, float]


class BusinessMetricsResponse(BaseModel):
    metrics: dict[str, float]


class ErrorResponse(BaseModel):
    detail: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)
