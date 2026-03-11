from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from app.core.config import settings
from app.core.io import load_joblib, load_json


@dataclass
class PredictionResult:
    customer_id: str
    churn_probability: float
    churn_risk_band: str


def load_model_artifacts():
    model = load_joblib(settings.model_path)
    feature_columns = load_json(settings.feature_columns_path)["feature_columns"]
    metrics = load_json(settings.metrics_path)
    threshold = float(metrics.get("recommended_threshold", 0.5))
    return model, feature_columns, threshold


def _risk_band(prob: float) -> str:
    if prob >= 0.75:
        return "critical"
    if prob >= 0.55:
        return "high"
    if prob >= 0.35:
        return "medium"
    return "low"


def score_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    model, feature_columns, threshold = load_model_artifacts()
    x = df.copy()
    for col in feature_columns:
        if col not in x.columns:
            x[col] = 0
    x = x[feature_columns]
    probs = model.predict_proba(x)[:, 1]
    out = df.copy()
    out["churn_probability"] = probs
    out["recommended_threshold"] = threshold
    out["predicted_churn"] = (out["churn_probability"] >= threshold).astype(int)
    out["churn_risk_band"] = out["churn_probability"].apply(_risk_band)
    return out
