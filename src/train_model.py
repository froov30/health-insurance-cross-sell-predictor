"""Train XGBoost model with SMOTE for cross-sell conversion prediction.

Full training pipeline: feature selection → preprocessing → SMOTE →
XGBoost → evaluation → persistence → database metadata logging.
"""
# ═══════════════════════════════════════════════════════════════════════════
# Imports
# ═══════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from src.config import (
    ALL_FEATURES,
    CATEGORICAL_FEATURES,
    CUSTOMER_ID_COLUMN,
    FEATURE_IMPORTANCE_PATH,
    METRICS_PATH,
    MODEL_PATH,
    NUMERIC_FEATURES,
    PREPROCESSOR_PATH,
    RANDOM_SEED,
    RAW_DATA_PATH,
    TARGET_COLUMN,
    TEST_SIZE,
)
from src.db_connection import load_customers_from_csv, save_model_metadata
from src.feature_selection import select_top_features

# ═══════════════════════════════════════════════════════════════════════════
# Module-Level Setup
# ═══════════════════════════════════════════════════════════════════════════
logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════
# Preprocessing
# ═══════════════════════════════════════════════════════════════════════════
def build_preprocessor() -> ColumnTransformer:
    """Build a ColumnTransformer for numeric scaling and categorical encoding."""
    return ColumnTransformer(
        transformers=[
            (
                "num",
                StandardScaler(),
                NUMERIC_FEATURES,
            ),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )


def build_model_pipeline(preprocessor: ColumnTransformer) -> ImbPipeline:
    """Build the full training pipeline: preprocessor → SMOTE → XGBoost."""
    xgb = XGBClassifier(
        n_estimators=220,
        max_depth=5,
        learning_rate=0.07,
        subsample=0.82,
        colsample_bytree=0.80,
        min_child_weight=4,
        gamma=0.15,
        reg_alpha=0.2,
        reg_lambda=1.2,
        scale_pos_weight=1.0,
        eval_metric="auc",
        random_state=RANDOM_SEED,
        n_jobs=-1,
        tree_method="hist",
    )
    return ImbPipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("smote", SMOTE(random_state=RANDOM_SEED, k_neighbors=5)),
            ("classifier", xgb),
        ]
    )


# ═══════════════════════════════════════════════════════════════════════════
# Feature Name Extraction
# ═══════════════════════════════════════════════════════════════════════════
def _feature_names_from_preprocessor(preprocessor: ColumnTransformer) -> list[str]:
    """Extract feature names from a fitted ColumnTransformer."""
    names: list[str] = []
    names.extend(NUMERIC_FEATURES)
    cat_encoder = preprocessor.named_transformers_["cat"]
    cat_names = cat_encoder.get_feature_names_out(CATEGORICAL_FEATURES).tolist()
    names.extend(cat_names)
    return names


# ═══════════════════════════════════════════════════════════════════════════
# Training Pipeline
# ═══════════════════════════════════════════════════════════════════════════
def train(
    data_path: Path = RAW_DATA_PATH,
    model_path: Path = MODEL_PATH,
    preprocessor_path: Path = PREPROCESSOR_PATH,
) -> dict:
    """Full training pipeline: feature selection, SMOTE, XGBoost, evaluation."""
    df = pd.read_csv(data_path)
    logger.info("Loaded %d records | positive rate: %.2f%%", len(df), df[TARGET_COLUMN].mean() * 100)

    # ── Feature selection ───────────────────────────────────────────────
    top_features, _ = select_top_features(df)
    logger.info("Top %d predictors (hypothesis testing): %s", len(top_features), top_features)

    feature_cols = [c for c in ALL_FEATURES if c in df.columns]
    X = df[feature_cols]
    y = df[TARGET_COLUMN]

    # ── Train/test split ────────────────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y
    )

    # ── Build and fit pipeline ──────────────────────────────────────────
    preprocessor = build_preprocessor()
    pipeline = build_model_pipeline(preprocessor)

    logger.info("Training XGBoost with SMOTE...")
    pipeline.fit(X_train, y_train)

    # ── Evaluation ──────────────────────────────────────────────────────
    y_proba = pipeline.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= 0.5).astype(int)

    auc = roc_auc_score(y_test, y_proba)
    metrics = {
        "model_version": "v1.0",
        "dataset_size": int(len(df)),
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "positive_class_rate": float(df[TARGET_COLUMN].mean()),
        "auc_roc": float(auc),
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_test, y_pred, zero_division=0)),
        "top_features_hypothesis": top_features,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "classification_report": classification_report(y_test, y_pred, output_dict=True),
    }

    fpr, tpr, thresholds = roc_curve(y_test, y_proba)
    metrics["roc_curve"] = {
        "fpr": fpr.tolist(),
        "tpr": tpr.tolist(),
    }

    # ── Feature importance ──────────────────────────────────────────────
    fitted_preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]
    feature_names = _feature_names_from_preprocessor(fitted_preprocessor)
    importances = classifier.feature_importances_

    importance_df = pd.DataFrame({"feature": feature_names, "importance": importances})
    importance_df = importance_df.sort_values("importance", ascending=False)

    # Aggregate one-hot importances back to original features
    aggregated: dict[str, float] = {}
    for _, row in importance_df.iterrows():
        fname = row["feature"]
        base = fname
        for orig in CATEGORICAL_FEATURES:
            if fname.startswith(orig + "_"):
                base = orig
                break
        aggregated[base] = aggregated.get(base, 0.0) + float(row["importance"])

    sorted_importance = sorted(aggregated.items(), key=lambda x: x[1], reverse=True)

    # ── Persist artifacts ───────────────────────────────────────────────
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path)
    joblib.dump(fitted_preprocessor, preprocessor_path)

    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    with open(FEATURE_IMPORTANCE_PATH, "w", encoding="utf-8") as f:
        json.dump(
            [{"feature": k, "importance": v} for k, v in sorted_importance],
            f,
            indent=2,
        )

    save_model_metadata(metrics, top_features)
    load_customers_from_csv(data_path, sample_size=5000)

    # ── Log results ─────────────────────────────────────────────────────
    logger.info("=== Model Evaluation ===")
    logger.info("AUC-ROC:   %.4f", metrics["auc_roc"])
    logger.info("Accuracy:  %.4f", metrics["accuracy"])
    logger.info("Precision: %.4f", metrics["precision"])
    logger.info("Recall:    %.4f", metrics["recall"])
    logger.info("F1:        %.4f", metrics["f1_score"])
    logger.info("Model saved to %s", model_path)

    return metrics


# ═══════════════════════════════════════════════════════════════════════════
# CLI Entry Point
# ═══════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="Train cross-sell XGBoost model")
    parser.add_argument("--data", type=str, default=str(RAW_DATA_PATH))
    args = parser.parse_args()
    train(Path(args.data))
