from __future__ import annotations

import numpy as np
import pandas as pd
import shap

from app.core.config import settings
from app.core.io import load_joblib, load_json


def global_importance(feature_df: pd.DataFrame, sample_size: int = 1000) -> pd.DataFrame:
    model = load_joblib(settings.model_path)
    feature_columns = load_json(settings.feature_columns_path)["feature_columns"]
    x = feature_df[feature_columns].fillna(0)
    x_sample = x.sample(n=min(sample_size, len(x)), random_state=42)

    # CalibratedClassifierCV stores estimator in base_estimator
    estimator = getattr(model, "base_estimator", model)

    pre = estimator.named_steps["preprocessor"]
    clf = estimator.named_steps["model"]
    x_transformed = pre.transform(x_sample)

    explainer = shap.TreeExplainer(clf) if hasattr(clf, "feature_importances_") else shap.LinearExplainer(clf, x_transformed)
    shap_values = explainer.shap_values(x_transformed)

    if isinstance(shap_values, list):
        values = np.abs(shap_values[1]).mean(axis=0)
    else:
        values = np.abs(shap_values).mean(axis=0)

    feature_names = pre.get_feature_names_out()
    imp = pd.DataFrame({"feature": feature_names, "importance": values}).sort_values("importance", ascending=False)
    return imp


def customer_explanation(customer_row: pd.DataFrame, top_n: int = 5) -> dict[str, object]:
    model = load_joblib(settings.model_path)
    feature_columns = load_json(settings.feature_columns_path)["feature_columns"]
    x = customer_row[feature_columns].fillna(0)

    estimator = getattr(model, "base_estimator", model)
    pre = estimator.named_steps["preprocessor"]
    clf = estimator.named_steps["model"]
    x_transformed = pre.transform(x)

    explainer = shap.TreeExplainer(clf) if hasattr(clf, "feature_importances_") else shap.LinearExplainer(clf, x_transformed)
    shap_values = explainer.shap_values(x_transformed)

    if isinstance(shap_values, list):
        row_vals = shap_values[1][0]
    else:
        row_vals = shap_values[0]

    feature_names = pre.get_feature_names_out()
    contrib = pd.DataFrame({"feature": feature_names, "shap_value": row_vals})
    contrib["abs"] = contrib["shap_value"].abs()
    top = contrib.sort_values("abs", ascending=False).head(top_n)

    return {
        "top_drivers": [
            {"feature": r.feature, "contribution": float(r.shap_value)} for r in top.itertuples(index=False)
        ]
    }
