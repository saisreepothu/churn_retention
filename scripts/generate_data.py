import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.core.config import settings
from app.services.pipeline_service import generate_data
from ml.synthetic.config import SyntheticConfig


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic raw customer data")
    parser.add_argument("--n-customers", type=int, default=8000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = SyntheticConfig(n_customers=args.n_customers, random_seed=args.seed)
    counts = generate_data(cfg)
    print(f"Generated data in {settings.data_raw_dir}")
    print(counts)


if __name__ == "__main__":
    main()
