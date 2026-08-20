"""Prove that Flask API endpoints return correct responses.

Verifies
--------
- GET /health returns 200 with status "healthy"
- GET /features returns all 18 required features
- POST /predict returns a valid conversion probability in [0, 1]
- POST /predict/batch returns correct count and prediction structure
- POST /predict with missing fields returns 400
"""
import sys
from pathlib import Path

import pytest

# ── Path bootstrap ──────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

MODEL_PATH = PROJECT_ROOT / "models" / "xgboost_cross_sell.pkl"


# ═══════════════════════════════════════════════════════════════════════════
# Fixtures
# ═══════════════════════════════════════════════════════════════════════════
@pytest.fixture(scope="module")
def client():
    """Create a Flask test client, skipping if model is not trained."""
    if not MODEL_PATH.exists():
        pytest.skip("Model not trained — run python run_setup.py first")

    from api.flask_api import app

    app.config["TESTING"] = True
    with app.test_client() as c:
        yield c


# ═══════════════════════════════════════════════════════════════════════════
# Tests
# ═══════════════════════════════════════════════════════════════════════════
def test_health_returns_200(client):
    """Health endpoint must return 200 and status 'healthy'."""
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.get_json()["status"] == "healthy"


def test_features_lists_all_18(client):
    """Features endpoint must list all 18 required input features."""
    resp = client.get("/features")
    assert resp.status_code == 200
    data = resp.get_json()
    assert "required_features" in data
    assert len(data["required_features"]) == 18


def test_predict_single_returns_valid_probability(client):
    """Single prediction must return a probability between 0 and 1."""
    from src.predict import get_default_customer

    payload = get_default_customer()
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 200
    data = resp.get_json()
    assert "conversion_probability" in data
    assert 0 <= data["conversion_probability"] <= 1


def test_predict_batch_returns_correct_count(client):
    """Batch prediction must return results for all submitted customers."""
    from src.predict import get_default_customer

    customers = [get_default_customer(), get_default_customer()]
    customers[1]["customer_id"] = "CUST0000002"
    resp = client.post("/predict/batch", json={"customers": customers})
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["count"] == 2
    assert len(data["predictions"]) == 2


def test_predict_missing_fields_returns_400(client):
    """Prediction with incomplete payload must return 400."""
    resp = client.post("/predict", json={"customer_id": "TEST"})
    assert resp.status_code == 400
    data = resp.get_json()
    assert "missing" in data
