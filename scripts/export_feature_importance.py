import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.core.config import settings
from ml.explainability.shap_explainer import global_importance


def main() -> None:
    features_path = settings.data_processed_dir / "customer_scored.csv"
    if not features_path.exists():
        raise FileNotFoundError("Run training first to create scored features.")

    feature_df = pd.read_csv(features_path)
    imp = global_importance(feature_df)
    out = settings.artifacts_dir / "feature_importance.csv"
    imp.to_csv(out, index=False)
    print(f"Feature importance saved: {out}")


if __name__ == "__main__":
    main()
