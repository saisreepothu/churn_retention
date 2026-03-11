from fastapi import APIRouter, HTTPException

from app.schemas.api import CustomerDetailResponse, RetentionResponse
from app.services.pipeline_service import customer_retention_recommendation, predict_customer
from ml.explainability.shap_explainer import customer_explanation

router = APIRouter(tags=["customer"])


@router.get("/customer/{customer_id}", response_model=CustomerDetailResponse)
def customer_detail(customer_id: str) -> CustomerDetailResponse:
    try:
        row = predict_customer(customer_id)
        row_df = row.to_frame().T
        explanation = customer_explanation(row_df)
        feature_map = {k: (None if str(v) == "nan" else v) for k, v in row.to_dict().items()}
        return CustomerDetailResponse(
            customer_id=customer_id,
            segment_name=str(row.get("segment_name", "Unknown")),
            churn_probability=float(row.get("churn_probability", 0.0)),
            churn_risk_band=str(row.get("churn_risk_band", "unknown")),
            features=feature_map,
            explanation=explanation,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/retention/recommendations/{customer_id}", response_model=RetentionResponse)
def retention_recommendation(customer_id: str) -> RetentionResponse:
    try:
        payload = customer_retention_recommendation(customer_id)
        return RetentionResponse(customer_id=customer_id, **payload)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
