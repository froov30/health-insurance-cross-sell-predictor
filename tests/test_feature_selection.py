"""Prove that hypothesis testing produces valid, ranked feature selections.

Verifies
--------
- t-tests produce results for all numeric features
- chi-square tests produce results for all categorical features
- All test results include p-values in [0, 1]
- Feature ranking produces exactly N top features
- Top features are a subset of ALL_FEATURES
- Effect sizes are computed for all results
"""
import sys
from pathlib import Path

import pytest
import numpy as np
import pandas as pd

# ── Path bootstrap ──────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    ALL_FEATURES,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
)
from src.feature_selection import (
    rank_features,
    run_chi_square_tests,
    run_t_tests,
)


# ═══════════════════════════════════════════════════════════════════════════
# Fixtures
# ═══════════════════════════════════════════════════════════════════════════
@pytest.fixture(scope="module")
def sample_df():
    """Generate a small synthetic DataFrame for testing."""
    rng = np.random.default_rng(42)
    n = 1000
    data = {
        "customer_age": rng.integers(22, 68, size=n),
        "policy_tenure_months": rng.integers(1, 180, size=n),
        "premium_amount": rng.uniform(3000, 50000, size=n),
        "claim_history_count": rng.poisson(0.6, size=n),
        "family_size": rng.integers(1, 7, size=n),
        "digital_engagement_score": rng.uniform(0, 100, size=n),
        "hospital_visits_last_year": rng.poisson(1.2, size=n),
        "previous_cross_sell_attempts": rng.integers(0, 6, size=n),
        "customer_satisfaction_score": rng.normal(3.8, 0.7, size=n).clip(1, 5),
        "annual_income": rng.uniform(300000, 3000000, size=n),
        "gender": rng.choice(["Male", "Female"], size=n),
        "region": rng.choice(["North", "South", "East", "West", "Central"], size=n),
        "existing_policy_type": rng.choice(["Life", "Motor", "Home", "Travel", "Personal Loan"], size=n),
        "chronic_condition_flag": rng.choice(["Yes", "No"], size=n, p=[0.18, 0.82]),
        "income_bracket": rng.choice(["Low", "Medium", "High", "Premium"], size=n),
        "wellness_program_enrolled": rng.choice(["Yes", "No"], size=n),
        "payment_mode": rng.choice(["Auto-debit", "Credit Card", "UPI", "Cash/Cheque"], size=n),
        "credit_score_band": rng.choice(["Poor", "Fair", "Good", "Excellent"], size=n),
        TARGET_COLUMN: rng.choice([0, 1], size=n, p=[0.92, 0.08]),
    }
    return pd.DataFrame(data)


# ═══════════════════════════════════════════════════════════════════════════
# Tests
# ═══════════════════════════════════════════════════════════════════════════
def test_t_tests_cover_all_numeric_features(sample_df):
    """t-tests must produce one result per numeric feature."""
    results = run_t_tests(sample_df)
    tested = {r.feature for r in results}
    assert tested == set(NUMERIC_FEATURES)


def test_chi_square_covers_all_categorical_features(sample_df):
    """Chi-square tests must produce one result per categorical feature."""
    results = run_chi_square_tests(sample_df)
    tested = {r.feature for r in results}
    assert tested == set(CATEGORICAL_FEATURES)


def test_p_values_are_valid(sample_df):
    """All p-values must be in [0, 1]."""
    t_results = run_t_tests(sample_df)
    chi_results = run_chi_square_tests(sample_df)
    for r in t_results + chi_results:
        assert 0 <= r.p_value <= 1, f"{r.feature}: p-value {r.p_value} out of range"


def test_ranking_produces_correct_count(sample_df):
    """rank_features must produce one entry per test result."""
    t_results = run_t_tests(sample_df)
    chi_results = run_chi_square_tests(sample_df)
    ranked = rank_features(t_results + chi_results)
    assert len(ranked) == len(NUMERIC_FEATURES) + len(CATEGORICAL_FEATURES)


def test_top_features_are_subset_of_all(sample_df):
    """Top N features must be a subset of ALL_FEATURES."""
    t_results = run_t_tests(sample_df)
    chi_results = run_chi_square_tests(sample_df)
    ranked = rank_features(t_results + chi_results)
    top_5 = [r["feature"] for r in ranked[:5]]
    for feat in top_5:
        assert feat in ALL_FEATURES, f"{feat} not in ALL_FEATURES"


def test_effect_sizes_are_computed(sample_df):
    """Every test result must include a non-None effect_size."""
    t_results = run_t_tests(sample_df)
    chi_results = run_chi_square_tests(sample_df)
    for r in t_results + chi_results:
        assert r.effect_size is not None, f"{r.feature}: missing effect_size"
