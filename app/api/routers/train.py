from fastapi import APIRouter, HTTPException

from app.schemas.api import TrainRequest, TrainResponse
from app.services.pipeline_service import train_pipeline

router = APIRouter(tags=["training"])


@router.post("/train", response_model=TrainResponse)
def train(request: TrainRequest) -> TrainResponse:
    try:
        metrics = train_pipeline(random_seed=request.random_seed)
        return TrainResponse(
            status="trained",
            winner_threshold=float(metrics.get("recommended_threshold", 0.5)),
            metrics=metrics,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
