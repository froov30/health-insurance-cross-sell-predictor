"""Prove that the trained model produces valid predictions.

Verifies
--------
- CrossSellPredictor loads the saved pipeline without error
- predict_one returns a probability in [0, 1]
- predict_one returns a binary prediction (0 or 1)
- predict_batch returns results for all records
- High-risk profile (chronic condition, wellness, high income) scores
  higher than low-risk profile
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
def predictor():
    """Load the trained CrossSellPredictor, skipping if model not found."""
    if not MODEL_PATH.exists():
        pytest.skip("Model not trained — run python run_setup.py first")
    from src.predict import CrossSellPredictor
    return CrossSellPredictor()


@pytest.fixture
def high_risk_customer():
    """Customer profile with strong conversion signals."""
    return {
        "customer_id": "HIGH_RISK_001",
        "customer_age": 42,
        "gender": "Female",
        "region": "South",
        "existing_policy_type": "Life",
        "policy_tenure_months": 120,
        "premium_amount": 35000.0,
        "claim_history_count": 0,
        "chronic_condition_flag": "Yes",
        "family_size": 4,
        "income_bracket": "Premium",
        "digital_engagement_score": 90.0,
        "hospital_visits_last_year": 5,
        "wellness_program_enrolled": "Yes",
        "payment_mode": "Auto-debit",
        "credit_score_band": "Excellent",
        "previous_cross_sell_attempts": 0,
        "customer_satisfaction_score": 4.8,
        "annual_income": 3000000.0,
    }


@pytest.fixture
def low_risk_customer():
    """Customer profile with weak conversion signals."""
    return {
        "customer_id": "LOW_RISK_001",
        "customer_age": 25,
        "gender": "Male",
        "region": "East",
        "existing_policy_type": "Travel",
        "policy_tenure_months": 3,
        "premium_amount": 3000.0,
        "claim_history_count": 5,
        "chronic_condition_flag": "No",
        "family_size": 1,
        "income_bracket": "Low",
        "digital_engagement_score": 10.0,
        "hospital_visits_last_year": 0,
        "wellness_program_enrolled": "No",
        "payment_mode": "Cash/Cheque",
        "credit_score_band": "Poor",
        "previous_cross_sell_attempts": 5,
        "customer_satisfaction_score": 2.0,
        "annual_income": 300000.0,
    }


# ═══════════════════════════════════════════════════════════════════════════
# Tests
# ═══════════════════════════════════════════════════════════════════════════
def test_predictor_loads(predictor):
    """CrossSellPredictor must initialise with a valid pipeline."""
    assert predictor.pipeline is not None
    assert predictor.model_version is not None


def test_predict_one_returns_valid_probability(predictor, high_risk_customer):
    """predict_one must return probability in [0, 1]."""
    result = predictor.predict_one(high_risk_customer)
    assert 0 <= result["conversion_probability"] <= 1


def test_predict_one_returns_binary_label(predictor, high_risk_customer):
    """predict_one must return conversion_prediction as 0 or 1."""
    result = predictor.predict_one(high_risk_customer)
    assert result["conversion_prediction"] in (0, 1)


def test_predict_batch_returns_all_results(predictor, high_risk_customer, low_risk_customer):
    """predict_batch must return one result per input record."""
    results = predictor.predict_batch([high_risk_customer, low_risk_customer])
    assert len(results) == 2


def test_high_risk_scores_higher(predictor, high_risk_customer, low_risk_customer):
    """A high-risk profile must score higher than a low-risk profile."""
    high_result = predictor.predict_one(high_risk_customer)
    low_result = predictor.predict_one(low_risk_customer)
    assert high_result["conversion_probability"] > low_result["conversion_probability"]
