import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.services.pipeline_service import generate_data, train_pipeline
from ml.synthetic.config import SyntheticConfig


def main() -> None:
    cfg = SyntheticConfig()
    generate_data(cfg)
    metrics = train_pipeline(random_seed=cfg.random_seed)
    print("End-to-end pipeline complete")
    print(metrics)


if __name__ == "__main__":
    main()
