from fastapi import APIRouter, HTTPException

from app.schemas.api import BusinessMetricsResponse, ModelMetricsResponse
from app.services.pipeline_service import business_metrics, model_metrics

router = APIRouter(prefix="/metrics", tags=["metrics"])


@router.get("/model", response_model=ModelMetricsResponse)
def get_model_metrics() -> ModelMetricsResponse:
    try:
        return ModelMetricsResponse(metrics=model_metrics())
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/business", response_model=BusinessMetricsResponse)
def get_business_metrics() -> BusinessMetricsResponse:
    try:
        return BusinessMetricsResponse(metrics=business_metrics())
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
