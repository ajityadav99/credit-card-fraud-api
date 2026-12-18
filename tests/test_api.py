import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]


def example(name):
    return json.loads((ROOT / "examples" / f"{name}.json").read_text())


@pytest.fixture(scope="session")
def client():
    if not (ROOT / "models" / "model.joblib").exists():
        from src.train import main
        main()
    from app.main import app
    with TestClient(app) as c:
        yield c


def test_health(client):
    assert client.get("/health").json()["model_loaded"] is True


def test_model_quality(client):
    m = client.get("/model-info").json()["test_metrics"]
    assert m["average_precision"] > 0.65
    assert m["cost_threshold"]["cost_eur"] < m["cost_if_no_model_eur"]


def test_fraud_example_flagged(client):
    r = client.post("/score", json=example("fraud"))
    assert r.status_code == 200 and r.json()["flagged"] is True


def test_legitimate_example_passes(client):
    assert client.post("/score", json=example("legitimate")).json()["flagged"] is False


def test_batch_keeps_order(client):
    r = client.post("/score/batch", json={"transactions": [example("legitimate"), example("fraud")]})
    assert [x["flagged"] for x in r.json()] == [False, True]


@pytest.mark.parametrize("change", [{"Amount": -1}, {"V1": "abc"}, {"V1": None}, {"V99": 1.0}])
def test_bad_input_rejected(client, change):
    assert client.post("/score", json=example("legitimate") | change).status_code == 422


def test_missing_field_rejected(client):
    body = example("legitimate")
    del body["V7"]
    assert client.post("/score", json=body).status_code == 422
