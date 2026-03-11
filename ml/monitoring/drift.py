from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class DriftReport:
    feature_drift: dict[str, float]
    prediction_drift: float
    segment_distribution_shift: float
    class_balance_shift: float


def psi(expected: pd.Series, actual: pd.Series, bins: int = 10) -> float:
    eps = 1e-6
    q = np.linspace(0, 1, bins + 1)
    cuts = np.unique(np.quantile(expected.dropna(), q))
    if len(cuts) < 3:
        return 0.0
    exp_bins = pd.cut(expected, bins=cuts, include_lowest=True)
    act_bins = pd.cut(actual, bins=cuts, include_lowest=True)
    exp_dist = exp_bins.value_counts(normalize=True).sort_index() + eps
    act_dist = act_bins.value_counts(normalize=True).sort_index() + eps
    return float(((act_dist - exp_dist) * np.log(act_dist / exp_dist)).sum())


def monitor_drift(
    baseline_features: pd.DataFrame,
    current_features: pd.DataFrame,
    baseline_preds: pd.Series,
    current_preds: pd.Series,
    baseline_segments: pd.Series,
    current_segments: pd.Series,
    baseline_labels: pd.Series,
    current_labels: pd.Series,
) -> DriftReport:
    numeric_cols = [c for c in baseline_features.columns if pd.api.types.is_numeric_dtype(baseline_features[c])]
    feature_drift = {c: psi(baseline_features[c], current_features[c]) for c in numeric_cols[:25]}

    pred_shift = abs(float(current_preds.mean() - baseline_preds.mean()))

    seg_dist_1 = baseline_segments.value_counts(normalize=True)
    seg_dist_2 = current_segments.value_counts(normalize=True)
    all_idx = seg_dist_1.index.union(seg_dist_2.index)
    seg_shift = float((seg_dist_1.reindex(all_idx, fill_value=0) - seg_dist_2.reindex(all_idx, fill_value=0)).abs().sum() / 2)

    class_shift = abs(float(current_labels.mean() - baseline_labels.mean()))

    return DriftReport(
        feature_drift=feature_drift,
        prediction_drift=pred_shift,
        segment_distribution_shift=seg_shift,
        class_balance_shift=class_shift,
    )
