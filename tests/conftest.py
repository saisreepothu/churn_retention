from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from app.core.config import settings
from app.services.pipeline_service import generate_data, train_pipeline
from ml.synthetic.config import SyntheticConfig


@pytest.fixture(scope="session", autouse=True)
def setup_pipeline() -> None:
    for p in [settings.data_raw_dir, settings.data_processed_dir, settings.artifacts_dir]:
        if p.exists():
            shutil.rmtree(p)
        p.mkdir(parents=True, exist_ok=True)

    cfg = SyntheticConfig(n_customers=2200, random_seed=42)
    generate_data(cfg)
    train_pipeline(random_seed=42)
