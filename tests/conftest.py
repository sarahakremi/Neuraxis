import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def tmp_config(tmp_path_factory):
    """A fast config (2 runs, short training) that writes models/reports in a temporary folder."""
    tmp = tmp_path_factory.mktemp("pipeline")
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    cfg["evaluation"] = {"n_runs": 2}
    cfg["model"]["max_epochs"] = 300
    cfg["paths"] = {"models_dir": str(tmp / "models"), "reports_dir": str(tmp / "reports")}
    path = tmp / "config.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


@pytest.fixture(scope="session")
def trained_pipeline(tmp_config):
    """Run train + quality gate once for all the tests that need a production model."""
    from src import evaluate, train
    from src.config import load_config
    train.main(tmp_config)
    evaluate.main(tmp_config)
    return load_config(tmp_config)
