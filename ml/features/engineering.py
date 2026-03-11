from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from app.core.logging import get_logger

logger = get_logger(__name__)


REFERENCE_DATE = pd.Timestamp("2026-01-01")


def build_customer_features(tables: dict[str, pd.DataFrame], reference_date: pd.Timestamp = REFERENCE_DATE) -> pd.DataFrame:
    customers = tables["customers"].copy()
    tx = tables["transactions"].copy()
    eng = tables["engagement"].copy()
    support = tables["support"].copy()
    churn = tables["churn"].copy()

    customers["signup_date"] = pd.to_datetime(customers["signup_date"], errors="coerce")
    tx["transaction_date"] = pd.to_datetime(tx["transaction_date"], errors="coerce")
    eng["event_date"] = pd.to_datetime(eng["event_date"], errors="coerce")
    support["ticket_date"] = pd.to_datetime(support["ticket_date"], errors="coerce")

    tx["net_revenue"] = (tx["order_value"].fillna(0) - tx["discount_amount"].fillna(0)).clip(lower=0)

    tx_agg = tx.groupby("customer_id", as_index=False).agg(
        frequency=("transaction_id", "count"),
        monetary=("net_revenue", "sum"),
        avg_order_value=("order_value", "mean"),
        last_transaction_date=("transaction_date", "max"),
        refund_rate=("refund_flag", "mean"),
        payment_failure_rate=("payment_status", lambda s: (s == "failed").mean()),
        discount_usage_rate=("discount_amount", lambda s: (s > 0).mean()),
        discount_total=("discount_amount", "sum"),
        revenue_last_30d=("net_revenue", lambda s: s[tx.loc[s.index, "transaction_date"] >= reference_date - pd.Timedelta(days=30)].sum()),
        revenue_last_90d=("net_revenue", lambda s: s[tx.loc[s.index, "transaction_date"] >= reference_date - pd.Timedelta(days=90)].sum()),
    )

    eng_agg = eng.groupby("customer_id", as_index=False).agg(
        session_count_total=("session_count", "sum"),
        feature_usage_total=("feature_usage_count", "sum"),
        login_count_total=("login_count", "sum"),
        minutes_active_total=("minutes_active", "sum"),
        days_active_last_30d=("days_active_last_30d", "max"),
        last_activity_date=("event_date", "max"),
    )

    support_agg = support.groupby("customer_id", as_index=False).agg(
        support_ticket_count=("ticket_id", "count"),
        avg_resolution_time_hours=("resolution_time_hours", "mean"),
        avg_csat=("csat_score", "mean"),
        last_support_date=("ticket_date", "max"),
    )

    feature_df = customers.merge(tx_agg, on="customer_id", how="left")
    feature_df = feature_df.merge(eng_agg, on="customer_id", how="left")
    feature_df = feature_df.merge(support_agg, on="customer_id", how="left")
    feature_df = feature_df.merge(churn[["customer_id", "churn_label"]], on="customer_id", how="left")

    feature_df["tenure_days"] = (reference_date - feature_df["signup_date"]).dt.days.clip(lower=0)
    feature_df["recency"] = (reference_date - feature_df["last_transaction_date"]).dt.days.fillna(999)
    feature_df["days_since_last_activity"] = (reference_date - feature_df["last_activity_date"]).dt.days.fillna(999)

    for col in [
        "frequency",
        "monetary",
        "avg_order_value",
        "refund_rate",
        "payment_failure_rate",
        "discount_usage_rate",
        "discount_total",
        "revenue_last_30d",
        "revenue_last_90d",
        "session_count_total",
        "feature_usage_total",
        "login_count_total",
        "minutes_active_total",
        "days_active_last_30d",
        "support_ticket_count",
        "avg_resolution_time_hours",
        "avg_csat",
    ]:
        feature_df[col] = pd.to_numeric(feature_df[col], errors="coerce").fillna(0)

    feature_df["support_ticket_rate"] = feature_df["support_ticket_count"] / feature_df["tenure_days"].replace(0, 1)
    feature_df["engagement_score"] = (
        0.25 * np.log1p(feature_df["session_count_total"])
        + 0.25 * np.log1p(feature_df["feature_usage_total"])
        + 0.2 * np.log1p(feature_df["login_count_total"])
        + 0.2 * np.log1p(feature_df["minutes_active_total"])
        + 0.1 * (feature_df["days_active_last_30d"] / 30)
    )
    feature_df["account_health_score"] = (
        0.35 * (1 / (1 + feature_df["recency"]))
        + 0.25 * (1 / (1 + feature_df["days_since_last_activity"]))
        + 0.2 * np.clip(1 - feature_df["payment_failure_rate"], 0, 1)
        + 0.2 * np.clip(feature_df["avg_csat"] / 5, 0, 1)
    )
    feature_df["revenue_at_risk_proxy"] = feature_df["revenue_last_90d"] * (
        0.6 * (1 - feature_df["account_health_score"]) + 0.4 * (feature_df["payment_failure_rate"] + feature_df["refund_rate"])
    )

    feature_df["churn_label"] = feature_df["churn_label"].fillna(0).astype(int)

    return feature_df


def persist_features(feature_df: pd.DataFrame, processed_dir: Path) -> Path:
    processed_dir.mkdir(parents=True, exist_ok=True)
    out_path = processed_dir / "customer_features.csv"
    feature_df.to_csv(out_path, index=False)
    logger.info("Saved customer features to %s", out_path)
    return out_path
