import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.core.config import settings
from app.core.io import save_json
from ml.monitoring.drift import monitor_drift


def main() -> None:
    baseline = settings.data_processed_dir / "baseline_scored.csv"
    current = settings.data_processed_dir / "customer_scored.csv"
    if not (baseline.exists() and current.exists()):
        print("Monitoring skipped: missing baseline or current scored dataset.")
        return

    b = pd.read_csv(baseline)
    c = pd.read_csv(current)
    report = monitor_drift(
        baseline_features=b,
        current_features=c,
        baseline_preds=b["churn_probability"],
        current_preds=c["churn_probability"],
        baseline_segments=b["segment_name"],
        current_segments=c["segment_name"],
        baseline_labels=b["churn_label"],
        current_labels=c["churn_label"],
    )

    output = settings.artifacts_dir / "monitoring_report.json"
    save_json(output, report.__dict__)
    print(f"Monitoring report written to {output}")


if __name__ == "__main__":
    main()
