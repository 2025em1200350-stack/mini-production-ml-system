import shutil

import pytest
from fastapi.testclient import TestClient

from src import config
from src.serving import app as app_module


@pytest.fixture(scope="module")
def client():
    with TestClient(app_module.app) as c:
        yield c


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["model_loaded"] and body["fallback_loaded"]


def test_model_info(client):
    assert "threshold" in client.get("/model-info").json()


def test_predict_contract(client, record):
    r = client.post("/predict", json=record)
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {"customerID", "churn_probability", "contact", "risk_band",
                         "threshold", "source", "model_version"}
    assert body["source"] == "model" and body["customerID"] == "TEST-0001"
    assert body["contact"] == (body["churn_probability"] >= body["threshold"])
    assert "x-request-id" in r.headers and "x-process-time-ms" in r.headers


@pytest.mark.parametrize("patch", [{"Contract": "Weekly"}, {"tenure": "abc"},
                                   {"MonthlyCharges": -1}, {"PhoneService": "No"}])
def test_predict_rejects_bad_payload(client, record, patch):
    r = client.post("/predict", json={**record, **patch})
    assert r.status_code == 422
    assert r.json()["error"] == "invalid_payload" and r.json()["details"]


def test_predict_rejects_non_json(client):
    r = client.post("/predict", content=b"not json", headers={"content-type": "application/json"})
    assert r.status_code == 422


def test_batch_endpoint(client, record):
    r = client.post("/predict/batch", json={"records": [record, {**record, "tenure": 60}]})
    assert r.status_code == 200 and r.json()["n"] == 2
    p = [x["churn_probability"] for x in r.json()["predictions"]]
    assert p[1] < p[0]                       # longer tenure -> lower risk


def test_batch_too_large_rejected(client, record):
    assert client.post("/predict/batch", json={"records": [record] * 1001}).status_code == 422


def test_api_degrades_to_fallback(tmp_path, record, monkeypatch):
    d = tmp_path / "a"
    shutil.copytree(config.ARTIFACTS, d, ignore=shutil.ignore_patterns("candidates"))
    (d / "model.joblib").unlink()
    monkeypatch.setenv("ARTIFACT_DIR", str(d))
    with TestClient(app_module.app) as c:
        h = c.get("/health").json()
        assert h["status"] == "degraded" and not h["model_loaded"] and h["detail"]
        r = c.post("/predict", json=record)
        assert r.status_code == 200 and r.json()["source"] == "fallback"
