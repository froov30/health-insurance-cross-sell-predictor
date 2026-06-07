"""Basic API tests for Flask cross-sell predictor."""
import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

MODEL_PATH = PROJECT_ROOT / "models" / "xgboost_cross_sell.pkl"


@pytest.fixture(scope="module")
def client():
    if not MODEL_PATH.exists():
        pytest.skip("Model not trained — run scripts/setup_project.py first")

    from app.flask_api import app

    app.config["TESTING"] = True
    with app.test_client() as c:
        yield c


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.get_json()["status"] == "healthy"


def test_features(client):
    resp = client.get("/features")
    assert resp.status_code == 200
    data = resp.get_json()
    assert "required_features" in data
    assert len(data["required_features"]) == 18


def test_predict_single(client):
    from src.predict import get_default_customer

    payload = get_default_customer()
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 200
    data = resp.get_json()
    assert "conversion_probability" in data
    assert 0 <= data["conversion_probability"] <= 1


def test_predict_batch(client):
    from src.predict import get_default_customer

    customers = [get_default_customer(), get_default_customer()]
    customers[1]["customer_id"] = "CUST0000002"
    resp = client.post("/predict/batch", json={"customers": customers})
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["count"] == 2
    assert len(data["predictions"]) == 2
