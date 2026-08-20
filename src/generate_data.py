"""Generate synthetic health insurance cross-sell customer dataset (~380K records).

Creates a realistic, class-imbalanced dataset with engineered signal in features
to simulate health insurance cross-sell conversion patterns.
"""
# ═══════════════════════════════════════════════════════════════════════════
# Imports
# ═══════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    ALL_FEATURES,
    CATEGORICAL_FEATURES,
    CUSTOMER_ID_COLUMN,
    DATASET_SIZE,
    NUMERIC_FEATURES,
    POSITIVE_CLASS_RATE,
    RANDOM_SEED,
    RAW_DATA_PATH,
    TARGET_COLUMN,
)

# ═══════════════════════════════════════════════════════════════════════════
# Module-Level Setup
# ═══════════════════════════════════════════════════════════════════════════
logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════════
def _sigmoid(x: np.ndarray) -> np.ndarray:
    """Standard sigmoid activation function."""
    return 1.0 / (1.0 + np.exp(-x))


# ═══════════════════════════════════════════════════════════════════════════
# Dataset Generation
# ═══════════════════════════════════════════════════════════════════════════
def generate_dataset(n_rows: int = DATASET_SIZE, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Create a realistic, class-imbalanced cross-sell dataset with signal in features."""
    rng = np.random.default_rng(seed)

    # ── Categorical features ────────────────────────────────────────────
    gender = rng.choice(["Male", "Female"], size=n_rows, p=[0.52, 0.48])
    region = rng.choice(
        ["North", "South", "East", "West", "Central"],
        size=n_rows,
        p=[0.22, 0.24, 0.18, 0.20, 0.16],
    )
    existing_policy_type = rng.choice(
        ["Life", "Motor", "Home", "Travel", "Personal Loan"],
        size=n_rows,
        p=[0.35, 0.28, 0.15, 0.12, 0.10],
    )
    chronic_condition_flag = rng.choice(["Yes", "No"], size=n_rows, p=[0.18, 0.82])
    income_bracket = rng.choice(
        ["Low", "Medium", "High", "Premium"],
        size=n_rows,
        p=[0.25, 0.40, 0.25, 0.10],
    )
    wellness_program_enrolled = rng.choice(["Yes", "No"], size=n_rows, p=[0.32, 0.68])
    payment_mode = rng.choice(
        ["Auto-debit", "Credit Card", "UPI", "Cash/Cheque"],
        size=n_rows,
        p=[0.45, 0.30, 0.20, 0.05],
    )
    credit_score_band = rng.choice(
        ["Poor", "Fair", "Good", "Excellent"],
        size=n_rows,
        p=[0.12, 0.28, 0.40, 0.20],
    )

    # ── Numeric features ────────────────────────────────────────────────
    customer_age = rng.integers(22, 68, size=n_rows)
    policy_tenure_months = rng.integers(1, 180, size=n_rows)
    family_size = rng.integers(1, 7, size=n_rows)
    claim_history_count = rng.poisson(lam=0.6, size=n_rows)
    hospital_visits_last_year = rng.poisson(lam=1.2, size=n_rows)
    previous_cross_sell_attempts = rng.integers(0, 6, size=n_rows)

    income_map = {"Low": 350000, "Medium": 750000, "High": 1500000, "Premium": 3000000}
    annual_income = np.array([income_map[b] for b in income_bracket])
    annual_income = annual_income * rng.uniform(0.85, 1.15, size=n_rows)

    premium_amount = annual_income * rng.uniform(0.008, 0.025, size=n_rows)
    digital_engagement_score = rng.beta(2.5, 2.0, size=n_rows) * 100
    customer_satisfaction_score = rng.normal(3.8, 0.7, size=n_rows).clip(1, 5)

    # ── Latent conversion propensity ────────────────────────────────────
    chronic_yes = (chronic_condition_flag == "Yes").astype(float)
    wellness_yes = (wellness_program_enrolled == "Yes").astype(float)
    high_income = np.isin(income_bracket, ["High", "Premium"]).astype(float)
    good_credit = np.isin(credit_score_band, ["Good", "Excellent"]).astype(float)
    life_policy = (existing_policy_type == "Life").astype(float)
    auto_debit = (payment_mode == "Auto-debit").astype(float)

    logit = (
        -3.2
        + 0.85 * chronic_yes
        + 0.55 * wellness_yes
        + 0.45 * (hospital_visits_last_year / 5.0)
        + 0.35 * high_income
        + 0.30 * good_credit
        + 0.28 * life_policy
        + 0.25 * (digital_engagement_score / 100.0)
        + 0.22 * auto_debit
        + 0.18 * (policy_tenure_months / 60.0)
        - 0.20 * (claim_history_count / 3.0)
        - 0.15 * (previous_cross_sell_attempts / 3.0)
        + 0.10 * (customer_satisfaction_score / 5.0)
        - 0.08 * (customer_age - 40) / 20.0
        + rng.normal(0, 0.62, size=n_rows)
    )

    prob = _sigmoid(logit)
    # Calibrate to target positive rate
    threshold = np.quantile(prob, 1 - POSITIVE_CLASS_RATE)
    target = (prob >= threshold).astype(int)

    # ── Assemble DataFrame ──────────────────────────────────────────────
    df = pd.DataFrame(
        {
            CUSTOMER_ID_COLUMN: [f"CUST{str(i + 1).zfill(7)}" for i in range(n_rows)],
            "customer_age": customer_age,
            "gender": gender,
            "region": region,
            "existing_policy_type": existing_policy_type,
            "policy_tenure_months": policy_tenure_months,
            "premium_amount": np.round(premium_amount, 2),
            "claim_history_count": claim_history_count,
            "chronic_condition_flag": chronic_condition_flag,
            "family_size": family_size,
            "income_bracket": income_bracket,
            "digital_engagement_score": np.round(digital_engagement_score, 2),
            "hospital_visits_last_year": hospital_visits_last_year,
            "wellness_program_enrolled": wellness_program_enrolled,
            "payment_mode": payment_mode,
            "credit_score_band": credit_score_band,
            "previous_cross_sell_attempts": previous_cross_sell_attempts,
            "customer_satisfaction_score": np.round(customer_satisfaction_score, 2),
            "annual_income": np.round(annual_income, 2),
            TARGET_COLUMN: target,
        }
    )

    return df[[CUSTOMER_ID_COLUMN] + ALL_FEATURES + [TARGET_COLUMN]]


# ═══════════════════════════════════════════════════════════════════════════
# Save to Disk
# ═══════════════════════════════════════════════════════════════════════════
def save_dataset(output_path: Path = RAW_DATA_PATH, n_rows: int = DATASET_SIZE) -> pd.DataFrame:
    """Generate and save the synthetic dataset to CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_dataset(n_rows=n_rows)
    df.to_csv(output_path, index=False)
    positive_rate = df[TARGET_COLUMN].mean()
    logger.info("Saved %d records to %s (positive rate: %.2f%%)", len(df), output_path, positive_rate * 100)
    return df


# ═══════════════════════════════════════════════════════════════════════════
# CLI Entry Point
# ═══════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="Generate cross-sell customer dataset")
    parser.add_argument("--rows", type=int, default=DATASET_SIZE)
    parser.add_argument("--output", type=str, default=str(RAW_DATA_PATH))
    args = parser.parse_args()
    save_dataset(Path(args.output), n_rows=args.rows)
