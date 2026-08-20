"""Project configuration and paths.

Single source of truth for all tuneable values: paths, feature lists,
hyperparameters, and dataset parameters.  Nothing is hardcoded elsewhere.
"""
# ═══════════════════════════════════════════════════════════════════════════
# Imports
# ═══════════════════════════════════════════════════════════════════════════
from pathlib import Path

# ═══════════════════════════════════════════════════════════════════════════
# Paths
# ═══════════════════════════════════════════════════════════════════════════
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"

RAW_DATA_PATH = DATA_DIR / "customer_cross_sell.csv"
DB_PATH = DATA_DIR / "cross_sell.db"
MODEL_PATH = MODELS_DIR / "xgboost_cross_sell.pkl"
PREPROCESSOR_PATH = MODELS_DIR / "preprocessor.pkl"
METRICS_PATH = MODELS_DIR / "model_metrics.json"
FEATURE_IMPORTANCE_PATH = MODELS_DIR / "feature_importance.json"
TOP_FEATURES_PATH = MODELS_DIR / "top_features.json"

# ═══════════════════════════════════════════════════════════════════════════
# Feature Definitions
# ═══════════════════════════════════════════════════════════════════════════
TARGET_COLUMN = "health_insurance_purchased"
CUSTOMER_ID_COLUMN = "customer_id"

NUMERIC_FEATURES = [
    "customer_age",
    "policy_tenure_months",
    "premium_amount",
    "claim_history_count",
    "family_size",
    "digital_engagement_score",
    "hospital_visits_last_year",
    "previous_cross_sell_attempts",
    "customer_satisfaction_score",
    "annual_income",
]

CATEGORICAL_FEATURES = [
    "gender",
    "region",
    "existing_policy_type",
    "chronic_condition_flag",
    "income_bracket",
    "wellness_program_enrolled",
    "payment_mode",
    "credit_score_band",
]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# ═══════════════════════════════════════════════════════════════════════════
# Synthetic Dataset Parameters
# ═══════════════════════════════════════════════════════════════════════════
DATASET_SIZE = 380_000
POSITIVE_CLASS_RATE = 0.08  # ~8% conversion (class-imbalanced)
RANDOM_SEED = 42

# ═══════════════════════════════════════════════════════════════════════════
# Model Training
# ═══════════════════════════════════════════════════════════════════════════
TEST_SIZE = 0.2
TOP_N_FEATURES = 8
HYPOTHESIS_ALPHA = 0.05
