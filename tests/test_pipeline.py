import json
from pathlib import Path

import pytest
import yaml

from src.data import load_wdbc
from src.monitor import drift_report
from src.registry import load_metadata
from src.service import InvalidInputError, PredictionService


def test_candidate_is_promoted(trained_pipeline):
    models = Path(trained_pipeline["paths"]["models_dir"])
    meta = load_metadata(models / "production")
    assert meta is not None
    assert meta["metrics"]["accuracy"] >= trained_pipeline["quality_gate"]["min_accuracy"]
    assert meta["metrics"]["screening_recall"] >= trained_pipeline["quality_gate"]["min_screening_recall"]
    history = json.loads((models / "registry.json").read_text())
    assert history[-1]["status"] == "promoted"


def test_gate_rejects_a_bad_model(trained_pipeline, tmp_config, tmp_path):
    from src import evaluate
    cfg = yaml.safe_load(Path(tmp_config).read_text())
    cfg["quality_gate"]["min_accuracy"] = 1.01          # impossible
    strict = tmp_path / "strict.yaml"
    strict.write_text(yaml.safe_dump(cfg))
    with pytest.raises(SystemExit):
        evaluate.main(strict)


def test_service_predictions(trained_pipeline):
    service = PredictionService(trained_pipeline["paths"]["models_dir"])
    X, y = load_wdbc()
    out = service.predict(X.head(5))
    assert len(out) == 5
    for r in out:
        assert 0 <= r["probability_malignant"] <= 1
        assert r["label"] in ("benign", "malignant")
    screening = service.predict(X.head(5), mode="screening")
    assert all(r["threshold"] <= 0.5 for r in screening)
    assert all(isinstance(r["uncertain"], bool) for r in out)
    with pytest.raises(InvalidInputError):
        service.predict([{"mean_radius": 10}])                  # 29 features missing


def test_drift_is_detected(trained_pipeline):
    meta = load_metadata(Path(trained_pipeline["paths"]["models_dir"]) / "production")
    X, _ = load_wdbc()
    normal = X.sample(50, random_state=1)
    drifted = normal.copy()
    size_cols = [c for c in X.columns if any(k in c for k in ("radius", "perimeter", "area"))]
    drifted[size_cols] *= 1.6
    cfg_mon = trained_pipeline["monitoring"]
    assert not drift_report(normal, meta["reference_stats"], meta["features"], cfg_mon)["retraining_recommended"]
    assert drift_report(drifted, meta["reference_stats"], meta["features"], cfg_mon)["retraining_recommended"]
