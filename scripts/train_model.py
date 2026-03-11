import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.core.config import settings
from app.services.pipeline_service import train_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Train segmentation + churn model")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    metrics = train_pipeline(random_seed=args.seed)
    print("Training completed.")
    print(f"Model metrics saved to {settings.metrics_path}")
    print(metrics)


if __name__ == "__main__":
    main()
