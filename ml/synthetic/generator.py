from __future__ import annotations

from dataclasses import asdict
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from app.core.logging import get_logger
from ml.synthetic.config import SyntheticConfig

logger = get_logger(__name__)


PROFILES = {
    "high_value_loyal": {
        "p": 0.22,
        "base_churn": 0.05,
        "order_mean": 120,
        "discount_sensitivity": 0.08,
        "engagement": 0.9,
        "support_rate": 0.15,
        "payment_failure": 0.02,
    },
    "discount_sensitive": {
        "p": 0.24,
        "base_churn": 0.23,
        "order_mean": 70,
        "discount_sensitivity": 0.75,
        "engagement": 0.55,
        "support_rate": 0.25,
        "payment_failure": 0.06,
    },
    "new_low_engagement": {
        "p": 0.18,
        "base_churn": 0.31,
        "order_mean": 55,
        "discount_sensitivity": 0.35,
        "engagement": 0.25,
        "support_rate": 0.18,
        "payment_failure": 0.08,
    },
    "support_heavy": {
        "p": 0.16,
        "base_churn": 0.34,
        "order_mean": 80,
        "discount_sensitivity": 0.32,
        "engagement": 0.48,
        "support_rate": 0.7,
        "payment_failure": 0.05,
    },
    "payment_friction": {
        "p": 0.2,
        "base_churn": 0.4,
        "order_mean": 85,
        "discount_sensitivity": 0.2,
        "engagement": 0.5,
        "support_rate": 0.22,
        "payment_failure": 0.22,
    },
}


def _pick_profile(rng: np.random.Generator, size: int) -> np.ndarray:
    names = list(PROFILES.keys())
    probs = [PROFILES[n]["p"] for n in names]
    return rng.choice(names, size=size, p=probs)


def _random_date(rng: np.random.Generator, start: pd.Timestamp, end: pd.Timestamp, size: int) -> pd.Series:
    delta = (end - start).days
    offsets = rng.integers(0, delta + 1, size=size)
    return pd.Series(start + pd.to_timedelta(offsets, unit="D"))


def _inject_quality_issues(df: pd.DataFrame, cfg: SyntheticConfig, rng: np.random.Generator) -> pd.DataFrame:
    out = df.copy()

    if cfg.missingness_rate > 0:
        candidate_cols = [c for c in out.columns if c not in {"customer_id", "transaction_id", "event_id", "ticket_id"}]
        n_cells = int(len(out) * len(candidate_cols) * cfg.missingness_rate)
        if n_cells > 0 and candidate_cols:
            rows = rng.integers(0, len(out), size=n_cells)
            cols = rng.choice(candidate_cols, size=n_cells)
            for r, c in zip(rows, cols):
                out.iat[r, out.columns.get_loc(c)] = np.nan

    if cfg.duplicate_rate > 0 and len(out) > 10:
        n_dup = int(len(out) * cfg.duplicate_rate)
        if n_dup > 0:
            dup_rows = out.sample(n=n_dup, random_state=cfg.random_seed)
            out = pd.concat([out, dup_rows], ignore_index=True)

    return out


def generate_synthetic_data(cfg: SyntheticConfig) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(cfg.random_seed)
    start = pd.Timestamp(cfg.start_date)
    end = pd.Timestamp(cfg.end_date)

    customer_ids = np.array([f"C{100000+i}" for i in range(cfg.n_customers)])
    profile = _pick_profile(rng, cfg.n_customers)
    signup_date = _random_date(rng, start, end - pd.Timedelta(days=90), cfg.n_customers)

    customers = pd.DataFrame(
        {
            "customer_id": customer_ids,
            "signup_date": signup_date,
            "acquisition_channel": rng.choice(["Organic", "Paid Search", "Referral", "Affiliate", "Social", "E-mail"], size=cfg.n_customers),
            "geography": rng.choice(["US", "CA", "UK", "DE", "IN", "AU", "us", "United States"], size=cfg.n_customers, p=[0.35, 0.1, 0.1, 0.08, 0.18, 0.07, 0.06, 0.06]),
            "age_bucket": rng.choice(["18-24", "25-34", "35-44", "45-54", "55+"], size=cfg.n_customers, p=[0.2, 0.3, 0.25, 0.16, 0.09]),
            "device_type": rng.choice(["iOS", "Android", "Web", "Desktop"], size=cfg.n_customers),
            "plan_type": rng.choice(["Free", "Basic", "Pro", "Enterprise"], size=cfg.n_customers, p=[0.18, 0.42, 0.31, 0.09]),
            "initial_contract_type": rng.choice(["Monthly", "Quarterly", "Annual"], size=cfg.n_customers, p=[0.55, 0.2, 0.25]),
            "latent_profile": profile,
        }
    )

    tx_frames: list[pd.DataFrame] = []
    engagement_frames: list[pd.DataFrame] = []
    support_frames: list[pd.DataFrame] = []
    churn_rows: list[dict[str, object]] = []

    tx_counter, event_counter, ticket_counter = 1, 1, 1
    for row in customers.itertuples(index=False):
        params = PROFILES[row.latent_profile]
        tenure_days = max((end - pd.Timestamp(row.signup_date)).days, 1)
        lambda_tx = max(0.2, (tenure_days / 30) * (0.18 + params["engagement"] * 0.22))
        n_tx = int(min(rng.poisson(lambda_tx), 120))

        tx_dates = pd.to_datetime(row.signup_date) + pd.to_timedelta(rng.integers(1, tenure_days + 1, size=max(n_tx, 1)), unit="D")
        tx_dates = tx_dates[tx_dates <= end]
        n_tx = len(tx_dates)

        if n_tx > 0:
            order_values = rng.lognormal(mean=np.log(params["order_mean"]), sigma=0.42, size=n_tx).clip(8, 2500)
            if rng.random() < cfg.noise_level:
                order_values[rng.integers(0, n_tx)] *= 6
            discount_ratio = rng.beta(2, 6, size=n_tx) * params["discount_sensitivity"]
            discounts = np.round(order_values * discount_ratio, 2)
            payment_failure = rng.random(n_tx) < params["payment_failure"]
            refunds = rng.random(n_tx) < (0.03 + 0.08 * params["discount_sensitivity"])

            tx_df = pd.DataFrame(
                {
                    "transaction_id": [f"T{tx_counter+i:09d}" for i in range(n_tx)],
                    "customer_id": row.customer_id,
                    "transaction_date": tx_dates,
                    "order_value": np.round(order_values, 2),
                    "discount_amount": discounts,
                    "payment_method": rng.choice(["Card", "PayPal", "Bank Transfer", "Wallet"], size=n_tx, p=[0.58, 0.19, 0.13, 0.1]),
                    "payment_status": np.where(payment_failure, "failed", "paid"),
                    "refund_flag": refunds.astype(int),
                    "product_category": rng.choice(["Core", "Add-On", "Premium Support", "Services"], size=n_tx, p=[0.5, 0.28, 0.12, 0.1]),
                }
            )
            tx_counter += n_tx
            tx_frames.append(tx_df)

        months = max(1, tenure_days // 30)
        monthly_points = pd.date_range(start=pd.Timestamp(row.signup_date), end=end, freq="MS")
        n_events = len(monthly_points)
        if n_events > 0:
            base_sessions = rng.poisson(8 * params["engagement"], size=n_events) + 1
            logins = base_sessions + rng.poisson(3, size=n_events)
            usage = np.round(base_sessions * rng.uniform(1.2, 4.3, size=n_events), 0)
            active_minutes = np.round(logins * rng.uniform(4, 18, size=n_events), 0)
            days_active = np.clip((base_sessions + rng.normal(0, 2, size=n_events)).astype(int), 0, 30)
            eng_df = pd.DataFrame(
                {
                    "event_id": [f"E{event_counter+i:09d}" for i in range(n_events)],
                    "customer_id": row.customer_id,
                    "event_date": monthly_points,
                    "session_count": base_sessions,
                    "feature_usage_count": usage,
                    "login_count": logins,
                    "minutes_active": active_minutes,
                    "days_active_last_30d": days_active,
                }
            )
            event_counter += n_events
            engagement_frames.append(eng_df)

        n_tickets = rng.poisson(months * params["support_rate"] * 0.7)
        if n_tickets > 0:
            ticket_dates = pd.to_datetime(row.signup_date) + pd.to_timedelta(rng.integers(1, tenure_days + 1, size=n_tickets), unit="D")
            ticket_dates = ticket_dates[ticket_dates <= end]
            n_tickets = len(ticket_dates)
            if n_tickets > 0:
                res_time = np.round(rng.lognormal(mean=2.2, sigma=0.55, size=n_tickets), 2)
                csat = np.clip(np.round(rng.normal(4.2 - params["support_rate"] * 1.8, 0.8, size=n_tickets), 1), 1, 5)
                support_df = pd.DataFrame(
                    {
                        "ticket_id": [f"S{ticket_counter+i:09d}" for i in range(n_tickets)],
                        "customer_id": row.customer_id,
                        "ticket_date": ticket_dates,
                        "ticket_type": rng.choice(["Billing", "Technical", "Cancellation", "General"], size=n_tickets, p=[0.25, 0.35, 0.15, 0.25]),
                        "resolution_time_hours": res_time,
                        "csat_score": csat,
                    }
                )
                ticket_counter += n_tickets
                support_frames.append(support_df)

        recency_proxy = tenure_days - int((end - tx_dates.max()).days) if n_tx > 0 else 999
        churn_score = (
            params["base_churn"]
            + 0.14 * (1 - params["engagement"])
            + 0.12 * params["payment_failure"]
            + 0.07 * params["support_rate"]
            + 0.08 * float(n_tx < 2)
            + 0.05 * float(recency_proxy < 20)
            + rng.normal(0, 0.04)
        )
        churn_prob = float(np.clip(churn_score, 0.01, 0.92))
        churn_label = int(rng.random() < churn_prob)
        churn_date = None
        if churn_label:
            churn_offset = int(rng.integers(max(30, tenure_days // 3), tenure_days + 1))
            churn_date = pd.Timestamp(row.signup_date) + timedelta(days=churn_offset)
            if churn_date > end:
                churn_date = end - timedelta(days=int(rng.integers(1, 40)))

        churn_rows.append(
            {
                "customer_id": row.customer_id,
                "churn_label": churn_label,
                "churn_probability_true": round(churn_prob, 4),
                "churn_date": churn_date,
            }
        )

    transactions = pd.concat(tx_frames, ignore_index=True) if tx_frames else pd.DataFrame()
    engagement = pd.concat(engagement_frames, ignore_index=True) if engagement_frames else pd.DataFrame()
    support = pd.concat(support_frames, ignore_index=True) if support_frames else pd.DataFrame()
    churn = pd.DataFrame(churn_rows)

    # Label noise
    noisy_mask = rng.random(len(churn)) < (cfg.noise_level * 0.25)
    churn.loc[noisy_mask, "churn_label"] = 1 - churn.loc[noisy_mask, "churn_label"]

    customers = _inject_quality_issues(customers, cfg, rng)
    transactions = _inject_quality_issues(transactions, cfg, rng)
    engagement = _inject_quality_issues(engagement, cfg, rng)
    support = _inject_quality_issues(support, cfg, rng)

    logger.info("Generated synthetic data for %s customers", cfg.n_customers)
    return {
        "customers": customers,
        "transactions": transactions,
        "engagement": engagement,
        "support": support,
        "churn": churn,
        "generation_config": pd.DataFrame([asdict(cfg)]),
    }


def write_raw_data(data: dict[str, pd.DataFrame], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, df in data.items():
        if isinstance(df, pd.DataFrame):
            df.to_csv(output_dir / f"{name}.csv", index=False)
    logger.info("Wrote synthetic raw data to %s", output_dir)
