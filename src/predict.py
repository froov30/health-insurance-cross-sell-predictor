"""Inference utilities for cross-sell conversion scoring.

Provides the ``CrossSellPredictor`` class that loads a trained XGBoost
pipeline and scores customers for health insurance cross-sell conversion.
"""
# ═══════════════════════════════════════════════════════════════════════════
# Imports
# ═══════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.config import (
    ALL_FEATURES,
    CUSTOMER_ID_COLUMN,
    FEATURE_IMPORTANCE_PATH,
    METRICS_PATH,
    MODEL_PATH,
    TARGET_COLUMN,
    TOP_FEATURES_PATH,
)

# ═══════════════════════════════════════════════════════════════════════════
# Module-Level Setup
# ═══════════════════════════════════════════════════════════════════════════
logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════
# Predictor
# ═══════════════════════════════════════════════════════════════════════════
class CrossSellPredictor:
    """Load trained pipeline and score customers."""

    def __init__(self, model_path: Path = MODEL_PATH) -> None:
        if not model_path.exists():
            raise FileNotFoundError(
                f"Model not found at {model_path}. Run: python run_setup.py"
            )
        self.pipeline = joblib.load(model_path)
        self.model_version = "v1.0"
        self._load_metadata()
        logger.info("CrossSellPredictor loaded (version %s)", self.model_version)

    def _load_metadata(self) -> None:
        """Load model metrics, top features, and feature importance from disk."""
        self.metrics: dict[str, Any] = {}
        self.top_features: list[str] = []
        self.feature_importance: list[dict] = []

        if METRICS_PATH.exists():
            with open(METRICS_PATH, encoding="utf-8") as f:
                self.metrics = json.load(f)
            self.model_version = self.metrics.get("model_version", "v1.0")

        if TOP_FEATURES_PATH.exists():
            with open(TOP_FEATURES_PATH, encoding="utf-8") as f:
                payload = json.load(f)
                self.top_features = payload.get("top_features", [])

        if FEATURE_IMPORTANCE_PATH.exists():
            with open(FEATURE_IMPORTANCE_PATH, encoding="utf-8") as f:
                self.feature_importance = json.load(f)

    def _prepare_input(self, record: dict[str, Any]) -> pd.DataFrame:
        """Extract expected features from a customer record."""
        row = {feat: record.get(feat) for feat in ALL_FEATURES}
        return pd.DataFrame([row])

    def predict_one(self, record: dict[str, Any], threshold: float = 0.5) -> dict[str, Any]:
        """Score a single customer for conversion probability."""
        X = self._prepare_input(record)
        proba = float(self.pipeline.predict_proba(X)[0, 1])
        pred = int(proba >= threshold)
        return {
            "customer_id": record.get(CUSTOMER_ID_COLUMN),
            "conversion_probability": round(proba, 4),
            "conversion_prediction": pred,
            "conversion_label": "Likely to Convert" if pred else "Unlikely to Convert",
            "model_version": self.model_version,
            "threshold": threshold,
        }

    def predict_batch(self, records: list[dict[str, Any]], threshold: float = 0.5) -> list[dict[str, Any]]:
        """Score multiple customers in one call."""
        if not records:
            return []
        df = pd.DataFrame(records)
        for feat in ALL_FEATURES:
            if feat not in df.columns:
                df[feat] = np.nan
        X = df[ALL_FEATURES]
        probas = self.pipeline.predict_proba(X)[:, 1]
        results = []
        for i, proba in enumerate(probas):
            pred = int(proba >= threshold)
            results.append(
                {
                    "customer_id": records[i].get(CUSTOMER_ID_COLUMN),
                    "conversion_probability": round(float(proba), 4),
                    "conversion_prediction": pred,
                    "conversion_label": "Likely to Convert" if pred else "Unlikely to Convert",
                    "model_version": self.model_version,
                    "threshold": threshold,
                }
            )
        return results

    def predict_from_dataframe(self, df: pd.DataFrame, threshold: float = 0.5) -> pd.DataFrame:
        """Score a DataFrame of customers and return results as DataFrame."""
        records = df.to_dict(orient="records")
        results = self.predict_batch(records, threshold=threshold)
        return pd.DataFrame(results)


# ═══════════════════════════════════════════════════════════════════════════
# Demo Helper
# ═══════════════════════════════════════════════════════════════════════════
def get_default_customer() -> dict[str, Any]:
    """Sample customer payload for demos."""
    return {
        CUSTOMER_ID_COLUMN: "CUST0000001",
        "customer_age": 42,
        "gender": "Female",
        "region": "South",
        "existing_policy_type": "Life",
        "policy_tenure_months": 48,
        "premium_amount": 18500.0,
        "claim_history_count": 0,
        "chronic_condition_flag": "Yes",
        "family_size": 4,
        "income_bracket": "High",
        "digital_engagement_score": 72.5,
        "hospital_visits_last_year": 3,
        "wellness_program_enrolled": "Yes",
        "payment_mode": "Auto-debit",
        "credit_score_band": "Good",
        "previous_cross_sell_attempts": 1,
        "customer_satisfaction_score": 4.2,
        "annual_income": 1200000.0,
    }
