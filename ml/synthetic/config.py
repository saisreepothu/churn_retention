from __future__ import annotations

from dataclasses import dataclass
from datetime import date


@dataclass
class SyntheticConfig:
    n_customers: int = 8000
    start_date: date = date(2023, 1, 1)
    end_date: date = date(2026, 1, 1)
    target_churn_rate: float = 0.22
    noise_level: float = 0.08
    missingness_rate: float = 0.03
    duplicate_rate: float = 0.01
    random_seed: int = 42
