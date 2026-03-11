from fastapi import APIRouter, HTTPException

from app.schemas.api import SegmentSummaryItem
from app.services.pipeline_service import get_segment_summary

router = APIRouter(prefix="/segments", tags=["segments"])


@router.get("/summary", response_model=list[SegmentSummaryItem])
def summary() -> list[SegmentSummaryItem]:
    try:
        df = get_segment_summary()
        return [SegmentSummaryItem(**r._asdict()) for r in df.itertuples(index=False)]
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
