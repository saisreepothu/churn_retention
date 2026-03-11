from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from app.core.logging import get_logger

logger = get_logger(__name__)


REQUIRED_SCHEMAS = {
    "customers": [
        "customer_id",
        "signup_date",
        "acquisition_channel",
        "geography",
        "age_bucket",
        "device_type",
        "plan_type",
        "initial_contract_type",
    ],
    "transactions": [
        "transaction_id",
        "customer_id",
        "transaction_date",
        "order_value",
        "discount_amount",
        "payment_method",
        "payment_status",
        "refund_flag",
        "product_category",
    ],
    "engagement": [
        "event_id",
        "customer_id",
        "event_date",
        "session_count",
        "feature_usage_count",
        "login_count",
        "minutes_active",
        "days_active_last_30d",
    ],
    "support": [
        "ticket_id",
        "customer_id",
        "ticket_date",
        "ticket_type",
        "resolution_time_hours",
        "csat_score",
    ],
    "churn": ["customer_id", "churn_label"],
}


@dataclass
class ValidationResult:
    errors: list[str]
    warnings: list[str]


class DataValidationError(Exception):
    pass


def load_raw_tables(raw_dir: Path) -> dict[str, pd.DataFrame]:
    tables: dict[str, pd.DataFrame] = {}
    for name in REQUIRED_SCHEMAS:
        path = raw_dir / f"{name}.csv"
        if not path.exists():
            raise FileNotFoundError(f"Missing required data file: {path}")
        tables[name] = pd.read_csv(path)
    return tables


def validate_schema(tables: dict[str, pd.DataFrame]) -> ValidationResult:
    errors: list[str] = []
    warnings: list[str] = []
    for name, cols in REQUIRED_SCHEMAS.items():
        table = tables.get(name)
        if table is None:
            errors.append(f"Table {name} not found")
            continue
        missing = [c for c in cols if c not in table.columns]
        if missing:
            errors.append(f"Table {name} missing columns: {missing}")
    for name, df in tables.items():
        dups = df.duplicated().sum()
        if dups > 0:
            warnings.append(f"Table {name} has {dups} duplicate rows")
    return ValidationResult(errors=errors, warnings=warnings)


def clean_tables(tables: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    out = {k: v.copy() for k, v in tables.items()}

    out["customers"]["signup_date"] = pd.to_datetime(out["customers"]["signup_date"], errors="coerce")
    out["transactions"]["transaction_date"] = pd.to_datetime(out["transactions"]["transaction_date"], errors="coerce")
    out["engagement"]["event_date"] = pd.to_datetime(out["engagement"]["event_date"], errors="coerce")
    out["support"]["ticket_date"] = pd.to_datetime(out["support"]["ticket_date"], errors="coerce")
    out["churn"]["churn_date"] = pd.to_datetime(out["churn"].get("churn_date"), errors="coerce")

    # Deduplicate by primary ID columns
    out["customers"] = out["customers"].drop_duplicates(subset=["customer_id"], keep="last")
    out["transactions"] = out["transactions"].drop_duplicates(subset=["transaction_id"], keep="last")
    out["engagement"] = out["engagement"].drop_duplicates(subset=["event_id"], keep="last")
    out["support"] = out["support"].drop_duplicates(subset=["ticket_id"], keep="last")
    out["churn"] = out["churn"].drop_duplicates(subset=["customer_id"], keep="last")

    # Standardize categories
    out["customers"]["geography"] = (
        out["customers"]["geography"].astype(str).str.strip().str.upper().replace({"UNITED STATES": "US"})
    )
    out["transactions"]["payment_status"] = (
        out["transactions"]["payment_status"].astype(str).str.lower().replace({"success": "paid", "fail": "failed"})
    )

    numeric_fill_medians = {
        ("transactions", "order_value"),
        ("transactions", "discount_amount"),
        ("engagement", "session_count"),
        ("engagement", "feature_usage_count"),
        ("engagement", "login_count"),
        ("engagement", "minutes_active"),
        ("engagement", "days_active_last_30d"),
        ("support", "resolution_time_hours"),
        ("support", "csat_score"),
    }
    for table_name, col in numeric_fill_medians:
        if col in out[table_name].columns:
            out[table_name][col] = pd.to_numeric(out[table_name][col], errors="coerce")
            out[table_name][col] = out[table_name][col].fillna(out[table_name][col].median())

    # Outlier clipping for noisy synthetic data
    if "order_value" in out["transactions"]:
        out["transactions"]["order_value"] = out["transactions"]["order_value"].clip(0, out["transactions"]["order_value"].quantile(0.995))
    if "resolution_time_hours" in out["support"]:
        out["support"]["resolution_time_hours"] = out["support"]["resolution_time_hours"].clip(
            0, out["support"]["resolution_time_hours"].quantile(0.995)
        )

    # Fill low-cardinality categorical missingness
    categorical_defaults = {
        ("customers", "acquisition_channel"): "Unknown",
        ("customers", "device_type"): "Unknown",
        ("customers", "plan_type"): "Unknown",
        ("transactions", "payment_method"): "Unknown",
        ("transactions", "product_category"): "Unknown",
        ("support", "ticket_type"): "Unknown",
    }
    for (table_name, col), fallback in categorical_defaults.items():
        if col in out[table_name].columns:
            out[table_name][col] = out[table_name][col].fillna(fallback)

    out["churn"]["churn_label"] = pd.to_numeric(out["churn"]["churn_label"], errors="coerce").fillna(0).astype(int)

    return out


def validate_and_clean(raw_dir: Path, processed_dir: Path) -> dict[str, pd.DataFrame]:
    tables = load_raw_tables(raw_dir)
    result = validate_schema(tables)
    if result.errors:
        raise DataValidationError("; ".join(result.errors))

    for w in result.warnings:
        logger.warning(w)

    cleaned = clean_tables(tables)
    processed_dir.mkdir(parents=True, exist_ok=True)
    for name, df in cleaned.items():
        df.to_csv(processed_dir / f"{name}.csv", index=False)

    logger.info("Validated and cleaned %d tables", len(cleaned))
    return cleaned
