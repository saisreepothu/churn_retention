from fastapi import APIRouter, HTTPException

from app.schemas.api import (
    BatchPredictRequest,
    BatchPredictResponse,
    CustomerPredictRequest,
    PredictionItem,
)
from app.services.pipeline_service import predict_batch, predict_customer

router = APIRouter(prefix="/predict", tags=["prediction"])


@router.post("/customer", response_model=PredictionItem)
def predict_one(request: CustomerPredictRequest) -> PredictionItem:
    try:
        row = predict_customer(request.customer_id)
        return PredictionItem(
            customer_id=str(row["customer_id"]),
            churn_probability=float(row["churn_probability"]),
            predicted_churn=int(row["predicted_churn"]),
            churn_risk_band=str(row["churn_risk_band"]),
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/batch", response_model=BatchPredictResponse)
def predict_many(request: BatchPredictRequest) -> BatchPredictResponse:
    try:
        df = predict_batch(request.customer_ids, request.top_n)
        return BatchPredictResponse(
            predictions=[
                PredictionItem(
                    customer_id=str(r.customer_id),
                    churn_probability=float(r.churn_probability),
                    predicted_churn=int(r.predicted_churn),
                    churn_risk_band=str(r.churn_risk_band),
                )
                for r in df.itertuples(index=False)
            ]
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
