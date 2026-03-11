from fastapi import APIRouter, HTTPException

from app.core.config import settings
from app.schemas.api import DataGenerateRequest, DataGenerateResponse
from app.services.pipeline_service import generate_data
from ml.synthetic.config import SyntheticConfig

router = APIRouter(prefix="/data", tags=["data"])


@router.post("/generate", response_model=DataGenerateResponse)
def generate(request: DataGenerateRequest) -> DataGenerateResponse:
    try:
        cfg = SyntheticConfig(**request.model_dump())
        counts = generate_data(cfg)
        return DataGenerateResponse(status="generated", generated_tables=counts, raw_data_path=str(settings.data_raw_dir))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
