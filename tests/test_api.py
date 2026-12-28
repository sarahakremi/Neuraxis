import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

import api.app as app_module  # noqa: E402
from src.data import load_wdbc  # noqa: E402
from src.service import PredictionService  # noqa: E402


@pytest.fixture
def client(trained_pipeline):
    app_module._service = PredictionService(trained_pipeline["paths"]["models_dir"])
    return TestClient(app_module.app)


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_predict_one_and_batch(client):
    X, _ = load_wdbc()
    sample = {"features": X.iloc[0].to_dict()}
    r = client.post("/predict", json=sample)
    assert r.status_code == 200
    assert r.json()["label"] in ("benign", "malignant")
    r = client.post("/predict/batch", json={"samples": [sample, sample]})
    assert r.status_code == 200 and len(r.json()) == 2


def test_bad_input_returns_422(client):
    r = client.post("/predict", json={"features": {"mean_radius": 10.0}})
    assert r.status_code == 422
