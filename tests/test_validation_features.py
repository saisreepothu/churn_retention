from __future__ import annotations

import pandas as pd

from app.core.config import settings


def test_features_created() -> None:
    path = settings.data_processed_dir / "customer_features.csv"
    assert path.exists()
    df = pd.read_csv(path)
    expected_cols = {
        "recency",
        "frequency",
        "monetary",
        "engagement_score",
        "support_ticket_rate",
        "payment_failure_rate",
        "discount_usage_rate",
        "tenure_days",
        "account_health_score",
        "revenue_at_risk_proxy",
    }
    assert expected_cols.issubset(df.columns)


def test_segments_created() -> None:
    path = settings.data_processed_dir / "customer_segments.csv"
    assert path.exists()
    df = pd.read_csv(path)
    assert "segment_name" in df.columns
    assert df["segment_name"].nunique() >= 3
