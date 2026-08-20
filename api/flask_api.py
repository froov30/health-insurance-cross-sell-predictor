"""Flask REST API for real-time cross-sell conversion scoring.

Endpoints
---------
GET  /health          — Service health check
GET  /metrics         — Model performance metrics
GET  /features        — Required feature schema and sample payload
POST /predict         — Score a single customer
POST /predict/batch   — Score multiple customers in one request
"""
# ═══════════════════════════════════════════════════════════════════════════
# Imports
# ═══════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import logging
import sys
from pathlib import Path

from flask import Flask, jsonify, request
from flask_cors import CORS

# ── Path bootstrap ──────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ALL_FEATURES, METRICS_PATH, TARGET_COLUMN
from src.db_connection import save_prediction
from src.predict import CrossSellPredictor, get_default_customer

# ═══════════════════════════════════════════════════════════════════════════
# Application Setup
# ═══════════════════════════════════════════════════════════════════════════
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)

predictor: CrossSellPredictor | None = None


def get_predictor() -> CrossSellPredictor:
    """Lazy-load the trained model pipeline."""
    global predictor
    if predictor is None:
        predictor = CrossSellPredictor()
    return predictor


# ═══════════════════════════════════════════════════════════════════════════
# Health & Metadata Endpoints
# ═══════════════════════════════════════════════════════════════════════════
@app.route("/health", methods=["GET"])
def health():
    """Service health check."""
    return jsonify({"status": "healthy", "service": "cross-sell-predictor"})


@app.route("/metrics", methods=["GET"])
def metrics():
    """Return model performance metrics."""
    import json

    if not METRICS_PATH.exists():
        return jsonify({"error": "Model not trained yet"}), 503
    with open(METRICS_PATH, encoding="utf-8") as f:
        data = json.load(f)
    return jsonify(
        {
            "auc_roc": data.get("auc_roc"),
            "accuracy": data.get("accuracy"),
            "precision": data.get("precision"),
            "recall": data.get("recall"),
            "f1_score": data.get("f1_score"),
            "dataset_size": data.get("dataset_size"),
            "top_features": data.get("top_features_hypothesis"),
            "model_version": data.get("model_version"),
        }
    )


@app.route("/features", methods=["GET"])
def features():
    """Return required feature schema and a sample payload."""
    return jsonify(
        {
            "required_features": ALL_FEATURES,
            "target_column": TARGET_COLUMN,
            "sample_payload": get_default_customer(),
        }
    )


# ═══════════════════════════════════════════════════════════════════════════
# Prediction Endpoints
# ═══════════════════════════════════════════════════════════════════════════
@app.route("/predict", methods=["POST"])
def predict_single():
    """Score a single customer for health insurance cross-sell conversion."""
    payload = request.get_json(silent=True)
    if not payload:
        return jsonify({"error": "JSON body required"}), 400

    missing = [f for f in ALL_FEATURES if f not in payload]
    if missing:
        return jsonify({"error": "Missing required features", "missing": missing}), 400

    threshold = float(payload.get("threshold", 0.5))
    try:
        result = get_predictor().predict_one(payload, threshold=threshold)
    except Exception as exc:
        logger.exception("Prediction failed for single customer")
        return jsonify({"error": str(exc)}), 500

    save_prediction(
        result.get("customer_id") or "API_SINGLE",
        result["conversion_probability"],
        result["conversion_prediction"],
        result["model_version"],
        source="api_single",
    )
    return jsonify(result)


@app.route("/predict/batch", methods=["POST"])
def predict_batch():
    """Score multiple customers in one request."""
    payload = request.get_json(silent=True)
    if not payload or "customers" not in payload:
        return jsonify({"error": "JSON body with 'customers' array required"}), 400

    customers = payload["customers"]
    if not isinstance(customers, list) or len(customers) == 0:
        return jsonify({"error": "'customers' must be a non-empty list"}), 400

    threshold = float(payload.get("threshold", 0.5))

    for i, record in enumerate(customers):
        missing = [f for f in ALL_FEATURES if f not in record]
        if missing:
            return jsonify({"error": f"Record {i} missing features", "missing": missing}), 400

    try:
        results = get_predictor().predict_batch(customers, threshold=threshold)
    except Exception as exc:
        logger.exception("Batch prediction failed")
        return jsonify({"error": str(exc)}), 500

    for r in results:
        save_prediction(
            r.get("customer_id") or "API_BATCH",
            r["conversion_probability"],
            r["conversion_prediction"],
            r["model_version"],
            source="api_batch",
        )

    likely = sum(r["conversion_prediction"] for r in results)
    return jsonify(
        {
            "count": len(results),
            "likely_converters": likely,
            "predictions": results,
        }
    )


# ═══════════════════════════════════════════════════════════════════════════
# Entry Point
# ═══════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
