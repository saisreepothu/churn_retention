from __future__ import annotations

import pandas as pd

from app.core.config import settings


def test_synthetic_files_exist() -> None:
    required = ["customers", "transactions", "engagement", "support", "churn"]
    for name in required:
        assert (settings.data_raw_dir / f"{name}.csv").exists()


def test_synthetic_customer_volume() -> None:
    customers = pd.read_csv(settings.data_raw_dir / "customers.csv")
    assert len(customers) >= 2000
    assert "customer_id" in customers.columns
