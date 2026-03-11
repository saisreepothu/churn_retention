from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from xgboost import XGBClassifier

from app.core.config import settings
from app.core.io import save_joblib, save_json
from app.core.logging import get_logger

logger = get_logger(__name__)


TARGET = "churn_label"
DROPS = {"customer_id", "signup_date", "last_transaction_date", "last_activity_date", "last_support_date", "churn_label"}


@dataclass
class TrainArtifacts:
    model: Any
    feature_columns: list[str]
    metrics: dict[str, float]
    threshold: float


def _build_preprocessor(df: pd.DataFrame) -> tuple[ColumnTransformer, list[str], list[str]]:
    feature_cols = [c for c in df.columns if c not in DROPS]
    x = df[feature_cols]
    cat_cols = [c for c in x.columns if x[c].dtype == "object"]
    num_cols = [c for c in x.columns if c not in cat_cols]

    pre = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                num_cols,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                cat_cols,
            ),
        ],
        remainder="drop",
    )
    return pre, num_cols, cat_cols


def _evaluate(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict[str, float]:
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    sorted_idx = np.argsort(-y_prob)
    top_decile = sorted_idx[: max(1, int(len(y_prob) * 0.1))]
    lift_top_decile = float(y_true[top_decile].mean() / max(y_true.mean(), 1e-9))

    return {
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "lift_top_decile": lift_top_decile,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def _best_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    grid = np.linspace(0.2, 0.8, 25)
    best_thr, best_score = 0.5, -1.0
    for thr in grid:
        y_pred = (y_prob >= thr).astype(int)
        score = f1_score(y_true, y_pred, zero_division=0)
        if score > best_score:
            best_score = score
            best_thr = float(thr)
    return best_thr


def train_models(feature_df: pd.DataFrame, random_state: int = 42) -> TrainArtifacts:
    df = feature_df.copy()
    df[TARGET] = df[TARGET].astype(int)

    pre, _, _ = _build_preprocessor(df)
    feature_cols = [c for c in df.columns if c not in DROPS]
    x = df[feature_cols]
    y = df[TARGET].to_numpy()

    x_train, x_temp, y_train, y_temp = train_test_split(x, y, test_size=0.3, random_state=random_state, stratify=y)
    x_val, x_test, y_val, y_test = train_test_split(x_temp, y_temp, test_size=0.5, random_state=random_state, stratify=y_temp)

    lr_pipeline = Pipeline(
        steps=[
            ("preprocessor", pre),
            (
                "model",
                LogisticRegression(
                    max_iter=2000,
                    class_weight="balanced",
                    n_jobs=None,
                    random_state=random_state,
                ),
            ),
        ]
    )

    xgb_pipeline = Pipeline(
        steps=[
            ("preprocessor", pre),
            (
                "model",
                XGBClassifier(
                    n_estimators=220,
                    max_depth=5,
                    learning_rate=0.05,
                    subsample=0.9,
                    colsample_bytree=0.9,
                    eval_metric="logloss",
                    random_state=random_state,
                    reg_lambda=1.0,
                ),
            ),
        ]
    )

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(settings.mlflow_experiment_name)

    with mlflow.start_run(run_name="churn_training"):
        lr_pipeline.fit(x_train, y_train)
        lr_val_prob = lr_pipeline.predict_proba(x_val)[:, 1]
        lr_thr = _best_threshold(y_val, lr_val_prob)
        lr_metrics = _evaluate(y_val, lr_val_prob, lr_thr)

        xgb_pipeline.fit(x_train, y_train)
        calibrated = CalibratedClassifierCV(xgb_pipeline, cv=3, method="sigmoid")
        calibrated.fit(x_train, y_train)
        xgb_val_prob = calibrated.predict_proba(x_val)[:, 1]
        xgb_thr = _best_threshold(y_val, xgb_val_prob)
        xgb_metrics = _evaluate(y_val, xgb_val_prob, xgb_thr)

        winner_name = "xgboost_calibrated" if xgb_metrics["pr_auc"] >= lr_metrics["pr_auc"] else "logistic_regression"
        winner = calibrated if winner_name == "xgboost_calibrated" else lr_pipeline
        winner_thr = xgb_thr if winner_name == "xgboost_calibrated" else lr_thr

        test_prob = winner.predict_proba(x_test)[:, 1]
        test_metrics = _evaluate(y_test, test_prob, winner_thr)

        metrics = {f"val_lr_{k}": v for k, v in lr_metrics.items()}
        metrics.update({f"val_xgb_{k}": v for k, v in xgb_metrics.items()})
        metrics.update({f"test_{k}": v for k, v in test_metrics.items()})
        metrics["recommended_threshold"] = winner_thr

        mlflow.log_param("winner_model", winner_name)
        mlflow.log_param("feature_count", len(feature_cols))
        mlflow.log_metric("churn_rate", float(y.mean()))
        for k, v in metrics.items():
            if isinstance(v, (int, float)):
                mlflow.log_metric(k, float(v))

        mlflow.sklearn.log_model(winner, "model")

    save_joblib(settings.model_path, winner)
    save_json(settings.feature_columns_path, {"feature_columns": feature_cols})
    save_json(settings.metrics_path, metrics)

    business_metrics = {
        "expected_revenue_saved_top_100": float(
            feature_df.assign(pred_prob=winner.predict_proba(x)[:, 1])
            .sort_values("pred_prob", ascending=False)
            .head(100)
            .eval("revenue_at_risk_proxy * pred_prob")
            .sum()
        ),
        "customers_scored": int(len(feature_df)),
        "base_churn_rate": float(y.mean()),
    }
    save_json(settings.business_metrics_path, business_metrics)

    logger.info("Trained model %s with threshold %.3f", winner_name, winner_thr)

    return TrainArtifacts(model=winner, feature_columns=feature_cols, metrics=metrics, threshold=winner_thr)
