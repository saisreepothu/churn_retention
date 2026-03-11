from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd


class InferenceLogger:
    def __init__(self, log_path: Path) -> None:
        self.log_path = log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, customer_id: str, churn_probability: float, segment: str, action: str) -> None:
        row = pd.DataFrame(
            [
                {
                    "timestamp": datetime.utcnow().isoformat(),
                    "customer_id": customer_id,
                    "churn_probability": churn_probability,
                    "segment": segment,
                    "action": action,
                }
            ]
        )
        if self.log_path.exists():
            row.to_csv(self.log_path, mode="a", index=False, header=False)
        else:
            row.to_csv(self.log_path, index=False)
