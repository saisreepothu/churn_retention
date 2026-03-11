from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


RFM_SEGMENT_NAMES = {
    "555": "High Value Loyalists",
    "155": "At-Risk High Revenue",
    "511": "New Low-Engagement Users",
    "315": "Discount-Dependent Repeat Buyers",
    "113": "Support-Heavy Churn Risk",
}


@dataclass
class SegmentationArtifacts:
    scaler: StandardScaler
    model: KMeans


def _score_quintiles(series: pd.Series, ascending: bool = True) -> pd.Series:
    ranks = series.rank(method="first", ascending=ascending)
    return pd.qcut(ranks, 5, labels=[1, 2, 3, 4, 5], duplicates="drop").astype(int)


def build_rule_based_segments(df: pd.DataFrame) -> pd.DataFrame:
    seg_df = df.copy()
    seg_df["r_score"] = _score_quintiles(seg_df["recency"], ascending=False)
    seg_df["f_score"] = _score_quintiles(seg_df["frequency"], ascending=True)
    seg_df["m_score"] = _score_quintiles(seg_df["monetary"], ascending=True)
    seg_df["rfm_code"] = seg_df[["r_score", "f_score", "m_score"]].astype(str).agg("".join, axis=1)

    def map_segment(row: pd.Series) -> str:
        if row["rfm_code"] in RFM_SEGMENT_NAMES:
            return RFM_SEGMENT_NAMES[row["rfm_code"]]
        if row["m_score"] >= 4 and row["r_score"] >= 4:
            return "High Value Loyalists"
        if row["m_score"] >= 4 and row["r_score"] <= 2:
            return "At-Risk High Revenue"
        if row["f_score"] <= 2 and row["tenure_days"] <= 90:
            return "New Low-Engagement Users"
        if row["discount_usage_rate"] > 0.6 and row["frequency"] >= 3:
            return "Discount-Dependent Repeat Buyers"
        if row["support_ticket_rate"] > 0.015 or row["payment_failure_rate"] > 0.15:
            return "Support-Heavy Churn Risk"
        return "Mid-Tier Stable"

    seg_df["segment_rule"] = seg_df.apply(map_segment, axis=1)
    return seg_df


def build_kmeans_segments(df: pd.DataFrame, n_clusters: int = 6, random_state: int = 42) -> tuple[pd.DataFrame, SegmentationArtifacts]:
    features = [
        "recency",
        "frequency",
        "monetary",
        "engagement_score",
        "support_ticket_rate",
        "payment_failure_rate",
        "discount_usage_rate",
        "revenue_at_risk_proxy",
    ]
    x = df[features].fillna(0)
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x)
    model = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=20)
    clusters = model.fit_predict(x_scaled)

    out = df.copy()
    out["segment_cluster"] = clusters

    cluster_stats = out.groupby("segment_cluster")[features].mean()
    cluster_map: dict[int, str] = {}
    for cid, stats in cluster_stats.iterrows():
        if stats["monetary"] > cluster_stats["monetary"].quantile(0.8) and stats["recency"] < cluster_stats["recency"].quantile(0.2):
            cluster_map[int(cid)] = "High Value Loyalists"
        elif stats["revenue_at_risk_proxy"] > cluster_stats["revenue_at_risk_proxy"].quantile(0.8):
            cluster_map[int(cid)] = "At-Risk High Revenue"
        elif stats["support_ticket_rate"] > cluster_stats["support_ticket_rate"].quantile(0.8):
            cluster_map[int(cid)] = "Support-Heavy Churn Risk"
        elif stats["discount_usage_rate"] > cluster_stats["discount_usage_rate"].quantile(0.8):
            cluster_map[int(cid)] = "Discount-Dependent Repeat Buyers"
        else:
            cluster_map[int(cid)] = f"Growth Cluster {int(cid)}"

    out["segment_name"] = out["segment_cluster"].map(cluster_map)
    return out, SegmentationArtifacts(scaler=scaler, model=model)


def segment_summary(df: pd.DataFrame) -> pd.DataFrame:
    summary = (
        df.groupby("segment_name", as_index=False)
        .agg(
            customers=("customer_id", "count"),
            avg_monetary=("monetary", "mean"),
            avg_churn=("churn_label", "mean"),
            avg_revenue_at_risk=("revenue_at_risk_proxy", "mean"),
            avg_engagement=("engagement_score", "mean"),
        )
        .sort_values("customers", ascending=False)
    )
    summary["interpretation"] = np.where(
        summary["avg_churn"] > 0.35,
        "Urgent retention playbook segment.",
        np.where(summary["avg_monetary"] > summary["avg_monetary"].median(), "Protect long-term value and loyalty.", "Nurture and activate."),
    )
    return summary
