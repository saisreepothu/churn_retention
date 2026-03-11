from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "Customer Segmentation, Churn Prediction, and Retention Decision Engine"
    env: Literal["dev", "prod", "test"] = "dev"
    log_level: str = "INFO"

    data_raw_dir: Path = Field(default=BASE_DIR / "data" / "raw")
    data_processed_dir: Path = Field(default=BASE_DIR / "data" / "processed")
    artifacts_dir: Path = Field(default=BASE_DIR / "artifacts")

    model_path: Path = Field(default=BASE_DIR / "artifacts" / "churn_model.joblib")
    segmenter_path: Path = Field(default=BASE_DIR / "artifacts" / "segmenter.joblib")
    scaler_path: Path = Field(default=BASE_DIR / "artifacts" / "segment_scaler.joblib")
    feature_columns_path: Path = Field(default=BASE_DIR / "artifacts" / "feature_columns.json")
    metrics_path: Path = Field(default=BASE_DIR / "artifacts" / "model_metrics.json")
    business_metrics_path: Path = Field(default=BASE_DIR / "artifacts" / "business_metrics.json")

    mlflow_tracking_uri: str = Field(default=f"file:{(BASE_DIR / 'artifacts' / 'mlruns').as_posix()}")
    mlflow_experiment_name: str = "churn_retention_engine"


settings = Settings()


def ensure_directories() -> None:
    settings.data_raw_dir.mkdir(parents=True, exist_ok=True)
    settings.data_processed_dir.mkdir(parents=True, exist_ok=True)
    settings.artifacts_dir.mkdir(parents=True, exist_ok=True)
