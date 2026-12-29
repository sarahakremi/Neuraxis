import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

import api.app as app_module  # noqa: E402
from src.data import load_wdbc  # noqa: E402
from src.service import PredictionService  # noqa: E402

KEY = "test-key-123"


@pytest.fixture
def client(trained_pipeline, monkeypatch):
    monkeypatch.setenv("NEURAXIS_API_KEY", KEY)
    monkeypatch.setenv("NEURAXIS_RATE_LIMIT", "1000")
    app_module._calls.clear()
    app_module._service = PredictionService(trained_pipeline["paths"]["models_dir"])
    return TestClient(app_module.app)


def sample():
    X, _ = load_wdbc()
    return {"features": X.iloc[0].to_dict()}


def test_health_is_public(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_predict_one_and_batch(client):
    h = {"X-API-Key": KEY}
    r = client.post("/predict", json=sample(), headers=h)
    assert r.status_code == 200
    assert r.json()["label"] in ("benign", "malignant")
    r = client.post("/predict/batch", json={"samples": [sample(), sample()]}, headers=h)
    assert r.status_code == 200 and len(r.json()) == 2


def test_bad_input_returns_422(client):
    r = client.post("/predict", json={"features": {"mean_radius": 10.0}}, headers={"X-API-Key": KEY})
    assert r.status_code == 422


def test_api_key_is_required(client):
    assert client.post("/predict", json=sample()).status_code == 401
    assert client.post("/predict", json=sample(), headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.get("/model-info").status_code == 401


def test_rate_limit(client, monkeypatch):
    monkeypatch.setenv("NEURAXIS_RATE_LIMIT", "3")
    app_module._calls.clear()
    h = {"X-API-Key": KEY}
    codes = [client.get("/model-info", headers=h).status_code for _ in range(5)]
    assert codes[:3] == [200, 200, 200] and codes[-1] == 429


def test_logs_have_no_patient_data(client, caplog):
    with caplog.at_level("INFO", logger="neuraxis.api"):
        client.post("/predict", json=sample(), headers={"X-API-Key": KEY})
    text = caplog.text
    assert "/predict" in text
    assert "mean_radius" not in text and "17.99" not in text
