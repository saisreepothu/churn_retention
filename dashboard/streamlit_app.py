from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from app.core.config import settings
from app.core.io import load_json
from app.services.pipeline_service import (
    customer_retention_recommendation,
    get_segment_summary,
    predict_batch,
    predict_customer,
)

st.set_page_config(page_title="Retention Decision Engine", layout="wide")
st.title("Customer Segmentation, Churn Prediction, and Retention Decision Engine")

SCORED_FILE = settings.data_processed_dir / "customer_scored.csv"
if not SCORED_FILE.exists():
    st.warning("No scored data found. Run data generation + training first.")
    st.stop()

scored = pd.read_csv(SCORED_FILE)
summary = get_segment_summary()

col1, col2, col3, col4 = st.columns(4)
col1.metric("Customers", f"{len(scored):,}")
col2.metric("Avg Churn Probability", f"{scored['churn_probability'].mean():.2%}")
col3.metric("Predicted Churn Count", int(scored["predicted_churn"].sum()))
col4.metric("Total Revenue At Risk", f"${scored['revenue_at_risk_proxy'].sum():,.0f}")

st.subheader("Segment Distribution")
fig_seg = px.bar(summary, x="segment_name", y="customers", color="avg_churn", title="Segments by Volume and Churn")
st.plotly_chart(fig_seg, use_container_width=True)

st.subheader("Churn Risk Leaderboard")
leaderboard = predict_batch(top_n=100)[
    ["customer_id", "segment_name", "churn_probability", "monetary", "revenue_at_risk_proxy", "churn_risk_band"]
]
st.dataframe(leaderboard, use_container_width=True)

st.subheader("Model Performance Snapshot")
if settings.metrics_path.exists():
    metrics = load_json(settings.metrics_path)
    perf = pd.DataFrame(
        [
            {"metric": k, "value": v}
            for k, v in metrics.items()
            if k
            in {
                "test_roc_auc",
                "test_pr_auc",
                "test_precision",
                "test_recall",
                "test_f1",
                "test_lift_top_decile",
                "recommended_threshold",
            }
        ]
    )
    st.dataframe(perf, use_container_width=True)

st.subheader("Feature Importance")
importance_file = settings.artifacts_dir / "feature_importance.csv"
if importance_file.exists():
    imp = pd.read_csv(importance_file).head(20)
    fig_imp = px.bar(imp, x="importance", y="feature", orientation="h", title="Top Churn Drivers")
    st.plotly_chart(fig_imp, use_container_width=True)
else:
    st.info("Feature importance artifact not generated yet.")

st.subheader("Customer Detail & Retention Recommendation")
selected = st.selectbox("Select customer", options=scored["customer_id"].head(2000).tolist())
if selected:
    row = predict_customer(selected)
    st.json(
        {
            "customer_id": selected,
            "segment_name": row.get("segment_name", "Unknown"),
            "churn_probability": float(row.get("churn_probability", 0.0)),
            "monetary": float(row.get("monetary", 0.0)),
            "revenue_at_risk_proxy": float(row.get("revenue_at_risk_proxy", 0.0)),
        }
    )
    rec = customer_retention_recommendation(selected)
    st.success(f"Action: {rec['action']} ({rec['priority']})")
    st.write(rec)

st.subheader("What-if Targeting Scenario")
budget = st.slider("Campaign capacity (customers)", min_value=50, max_value=1000, value=200, step=50)
cutoff = st.slider("Minimum churn probability", min_value=0.1, max_value=0.95, value=0.55, step=0.05)
scenario = scored[scored["churn_probability"] >= cutoff].sort_values("revenue_at_risk_proxy", ascending=False).head(budget)
expected_save = (scenario["revenue_at_risk_proxy"] * scenario["churn_probability"] * 0.18).sum()
st.write(f"Targeted customers: {len(scenario)}")
st.write(f"Estimated recoverable value: ${expected_save:,.0f}")
