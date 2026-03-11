from __future__ import annotations

from fastapi.testclient import TestClient

from app.api.main import app
from app.core.config import settings

client = TestClient(app)


def test_health_endpoint() -> None:
    res = client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"


def test_predict_customer_endpoint() -> None:
    import pandas as pd

    scored = pd.read_csv(settings.data_processed_dir / "customer_scored.csv")
    sample_customer = scored.iloc[0]["customer_id"]

    res = client.post("/predict/customer", json={"customer_id": sample_customer})
    assert res.status_code == 200
    payload = res.json()
    assert "churn_probability" in payload
    assert payload["customer_id"] == sample_customer


def test_inference_flow_retention() -> None:
    import pandas as pd

    scored = pd.read_csv(settings.data_processed_dir / "customer_scored.csv")
    sample_customer = scored.iloc[0]["customer_id"]

    res = client.get(f"/retention/recommendations/{sample_customer}")
    assert res.status_code == 200
    payload = res.json()
    assert set(payload).issuperset({"action", "reason", "priority", "expected_business_impact"})
