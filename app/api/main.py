from fastapi import FastAPI

from app.api.routers import customer, data, health, metrics, predict, segments, train
from app.core.config import ensure_directories, settings

ensure_directories()

app = FastAPI(title=settings.app_name, version="1.0.0")

app.include_router(health.router)
app.include_router(data.router)
app.include_router(train.router)
app.include_router(predict.router)
app.include_router(segments.router)
app.include_router(customer.router)
app.include_router(metrics.router)
