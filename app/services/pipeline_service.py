from __future__ import annotations

from pathlib import Path

import pandas as pd

from app.core.config import ensure_directories, settings
from app.core.io import load_json, save_joblib
from app.core.logging import get_logger
from ml.data.validation import validate_and_clean
from ml.features.engineering import build_customer_features, persist_features
from ml.inference.predictor import score_dataframe
from ml.inference.retention import recommend_retention_action
from ml.monitoring.inference_logger import InferenceLogger
from ml.segmentation.segmenter import build_kmeans_segments, build_rule_based_segments, segment_summary
from ml.synthetic.config import SyntheticConfig
from ml.synthetic.generator import generate_synthetic_data, write_raw_data
from ml.training.trainer import train_models

logger = get_logger(__name__)


FEATURE_FILE = settings.data_processed_dir / "customer_features.csv"
SEGMENT_FILE = settings.data_processed_dir / "customer_segments.csv"
SCORED_FILE = settings.data_processed_dir / "customer_scored.csv"
SEGMENT_SUMMARY_FILE = settings.artifacts_dir / "segment_summary.csv"
INFERENCE_LOG_FILE = settings.artifacts_dir / "inference_logs.csv"


class ProjectStateError(Exception):
    pass


def generate_data(cfg: SyntheticConfig) -> dict[str, int]:
    ensure_directories()
    payload = generate_synthetic_data(cfg)
    write_raw_data(payload, settings.data_raw_dir)
    counts = {k: int(len(v)) for k, v in payload.items() if isinstance(v, pd.DataFrame)}
    return counts


def preprocess_and_featurize() -> pd.DataFrame:
    ensure_directories()
    cleaned = validate_and_clean(settings.data_raw_dir, settings.data_processed_dir)
    features = build_customer_features(cleaned)
    persist_features(features, settings.data_processed_dir)
    return features


def run_segmentation(features: pd.DataFrame) -> pd.DataFrame:
    rfm = build_rule_based_segments(features)
    segmented, artifacts = build_kmeans_segments(rfm)
    segmented.to_csv(SEGMENT_FILE, index=False)

    summary = segment_summary(segmented)
    summary.to_csv(SEGMENT_SUMMARY_FILE, index=False)

    save_joblib(settings.scaler_path, artifacts.scaler)
    save_joblib(settings.segmenter_path, artifacts.model)

    return segmented


def train_pipeline(random_seed: int = 42) -> dict[str, float]:
    if not FEATURE_FILE.exists():
        features = preprocess_and_featurize()
    else:
        features = pd.read_csv(FEATURE_FILE)

    segmented = run_segmentation(features)
    artifacts = train_models(segmented, random_state=random_seed)

    scored = score_dataframe(segmented)
    scored.to_csv(SCORED_FILE, index=False)

    return artifacts.metrics


def _load_scored() -> pd.DataFrame:
    if not SCORED_FILE.exists():
        raise ProjectStateError("No scored dataset found. Run /train first.")
    return pd.read_csv(SCORED_FILE)


def get_segment_summary() -> pd.DataFrame:
    if SEGMENT_SUMMARY_FILE.exists():
        return pd.read_csv(SEGMENT_SUMMARY_FILE)
    scored = _load_scored()
    summary = segment_summary(scored)
    summary.to_csv(SEGMENT_SUMMARY_FILE, index=False)
    return summary


def predict_customer(customer_id: str) -> pd.Series:
    scored = _load_scored()
    match = scored.loc[scored["customer_id"] == customer_id]
    if match.empty:
        raise KeyError(f"Customer {customer_id} not found")
    return match.iloc[0]


def predict_batch(customer_ids: list[str] | None = None, top_n: int = 200) -> pd.DataFrame:
    scored = _load_scored()
    if customer_ids:
        scored = scored[scored["customer_id"].isin(customer_ids)]
    return scored.sort_values("churn_probability", ascending=False).head(top_n)


def customer_retention_recommendation(customer_id: str) -> dict[str, object]:
    row = predict_customer(customer_id)
    payload = recommend_retention_action(row)
    logger_ = InferenceLogger(INFERENCE_LOG_FILE)
    logger_.log(
        customer_id=customer_id,
        churn_probability=float(row["churn_probability"]),
        segment=str(row.get("segment_name", "Unknown")),
        action=str(payload["action"]),
    )
    return payload


def model_metrics() -> dict[str, float]:
    if not settings.metrics_path.exists():
        raise ProjectStateError("Model metrics not found. Run /train first.")
    return load_json(settings.metrics_path)


def business_metrics() -> dict[str, float]:
    if not settings.business_metrics_path.exists():
        raise ProjectStateError("Business metrics not found. Run /train first.")
    return load_json(settings.business_metrics_path)
