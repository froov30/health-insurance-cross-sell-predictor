"""Streamlit dashboard for health insurance cross-sell conversion scoring.

Interactive UI with four tabs: Single Customer scoring, Batch Scoring,
Model Insights (hypothesis tests, feature importance, ROC curve), and
Prediction History (SQLite audit log).
"""
# ═══════════════════════════════════════════════════════════════════════════
# Imports
# ═══════════════════════════════════════════════════════════════════════════
import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ── Path bootstrap ──────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    ALL_FEATURES,
    CATEGORICAL_FEATURES,
    FEATURE_IMPORTANCE_PATH,
    METRICS_PATH,
    NUMERIC_FEATURES,
    RAW_DATA_PATH,
    TOP_FEATURES_PATH,
)
from src.db_connection import get_model_metadata, get_recent_predictions, save_prediction
from src.predict import CrossSellPredictor, get_default_customer

# ═══════════════════════════════════════════════════════════════════════════
# Page Configuration
# ═══════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="Health Insurance Cross-Sell Predictor",
    page_icon="🏥",
    layout="wide",
)

st.title("Health Insurance Cross-Sell Conversion Predictor")
st.caption("XGBoost + SMOTE | 380K records | Chi-square & t-test feature selection")


# ═══════════════════════════════════════════════════════════════════════════
# Model Loading
# ═══════════════════════════════════════════════════════════════════════════
@st.cache_resource
def load_predictor():
    """Load the trained CrossSellPredictor (cached across sessions)."""
    return CrossSellPredictor()


try:
    predictor = load_predictor()
except FileNotFoundError as exc:
    st.error(str(exc))
    st.info("Run setup first: `python run_setup.py`")
    st.stop()

# ═══════════════════════════════════════════════════════════════════════════
# Sidebar — Model Metrics & Threshold
# ═══════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.header("Model Performance")
    if METRICS_PATH.exists():
        with open(METRICS_PATH, encoding="utf-8") as f:
            metrics = json.load(f)
        st.metric("AUC-ROC", f"{metrics['auc_roc']:.2%}")
        col1, col2 = st.columns(2)
        col1.metric("Precision", f"{metrics['precision']:.2%}")
        col2.metric("Recall", f"{metrics['recall']:.2%}")
        st.metric("F1 Score", f"{metrics['f1_score']:.2%}")
        st.metric("Dataset Size", f"{metrics['dataset_size']:,}")
    else:
        st.warning("Metrics file not found.")

    st.divider()
    threshold = st.slider("Conversion Threshold", 0.1, 0.9, 0.5, 0.05)

# ═══════════════════════════════════════════════════════════════════════════
# Tab Layout
# ═══════════════════════════════════════════════════════════════════════════
tab_score, tab_batch, tab_insights, tab_history = st.tabs(
    ["Single Customer", "Batch Scoring", "Model Insights", "Prediction History"]
)

# ── Single Customer Scoring ─────────────────────────────────────────────
with tab_score:
    st.subheader("Score a Single Customer")
    default = get_default_customer()

    col_a, col_b = st.columns(2)
    with col_a:
        customer_id = st.text_input("Customer ID", default["customer_id"])
        customer_age = st.number_input("Age", 18, 75, default["customer_age"])
        gender = st.selectbox("Gender", ["Male", "Female"], index=1 if default["gender"] == "Female" else 0)
        region = st.selectbox("Region", ["North", "South", "East", "West", "Central"], index=1)
        existing_policy_type = st.selectbox(
            "Existing Policy Type",
            ["Life", "Motor", "Home", "Travel", "Personal Loan"],
            index=0,
        )
        policy_tenure_months = st.number_input("Policy Tenure (months)", 1, 240, default["policy_tenure_months"])
        premium_amount = st.number_input("Premium Amount (INR)", 1000.0, 500000.0, default["premium_amount"])
        claim_history_count = st.number_input("Claim History Count", 0, 20, default["claim_history_count"])
        chronic_condition_flag = st.selectbox("Chronic Condition", ["Yes", "No"], index=0)

    with col_b:
        family_size = st.number_input("Family Size", 1, 10, default["family_size"])
        income_bracket = st.selectbox("Income Bracket", ["Low", "Medium", "High", "Premium"], index=2)
        digital_engagement_score = st.slider("Digital Engagement Score", 0.0, 100.0, default["digital_engagement_score"])
        hospital_visits_last_year = st.number_input("Hospital Visits (last year)", 0, 20, default["hospital_visits_last_year"])
        wellness_program_enrolled = st.selectbox("Wellness Program", ["Yes", "No"], index=0)
        payment_mode = st.selectbox("Payment Mode", ["Auto-debit", "Credit Card", "UPI", "Cash/Cheque"], index=0)
        credit_score_band = st.selectbox("Credit Score Band", ["Poor", "Fair", "Good", "Excellent"], index=2)
        previous_cross_sell_attempts = st.number_input("Previous Cross-sell Attempts", 0, 10, default["previous_cross_sell_attempts"])
        customer_satisfaction_score = st.slider("Satisfaction Score", 1.0, 5.0, default["customer_satisfaction_score"], 0.1)
        annual_income = st.number_input("Annual Income (INR)", 100000.0, 5000000.0, default["annual_income"])

    record = {
        "customer_id": customer_id,
        "customer_age": customer_age,
        "gender": gender,
        "region": region,
        "existing_policy_type": existing_policy_type,
        "policy_tenure_months": policy_tenure_months,
        "premium_amount": premium_amount,
        "claim_history_count": claim_history_count,
        "chronic_condition_flag": chronic_condition_flag,
        "family_size": family_size,
        "income_bracket": income_bracket,
        "digital_engagement_score": digital_engagement_score,
        "hospital_visits_last_year": hospital_visits_last_year,
        "wellness_program_enrolled": wellness_program_enrolled,
        "payment_mode": payment_mode,
        "credit_score_band": credit_score_band,
        "previous_cross_sell_attempts": previous_cross_sell_attempts,
        "customer_satisfaction_score": customer_satisfaction_score,
        "annual_income": annual_income,
    }

    if st.button("Predict Conversion", type="primary"):
        result = predictor.predict_one(record, threshold=threshold)
        save_prediction(
            result["customer_id"] or "UNKNOWN",
            result["conversion_probability"],
            result["conversion_prediction"],
            result["model_version"],
            source="streamlit",
        )

        m1, m2, m3 = st.columns(3)
        m1.metric("Conversion Probability", f"{result['conversion_probability']:.1%}")
        m2.metric("Prediction", result["conversion_label"])
        m3.metric("Threshold", f"{threshold:.0%}")

        color = "#2ecc71" if result["conversion_prediction"] else "#e74c3c"
        fig_gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=result["conversion_probability"] * 100,
                title={"text": "Cross-Sell Conversion Score"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": color},
                    "steps": [
                        {"range": [0, threshold * 100], "color": "#fadbd8"},
                        {"range": [threshold * 100, 100], "color": "#d5f5e3"},
                    ],
                    "threshold": {
                        "line": {"color": "black", "width": 2},
                        "thickness": 0.8,
                        "value": threshold * 100,
                    },
                },
            )
        )
        st.plotly_chart(fig_gauge, use_container_width=True)

# ── Batch Scoring ───────────────────────────────────────────────────────
with tab_batch:
    st.subheader("Batch Customer Scoring")
    st.write("Upload a CSV with customer feature columns (see README for schema).")

    if RAW_DATA_PATH.exists():
        sample_df = pd.read_csv(RAW_DATA_PATH, nrows=5)
        demo_cols = [c for c in sample_df.columns if c != "health_insurance_purchased"]
        st.download_button(
            "Download sample CSV template",
            sample_df[demo_cols].to_csv(index=False),
            "sample_customers.csv",
            "text/csv",
        )

    uploaded = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded:
        batch_df = pd.read_csv(uploaded)
        st.dataframe(batch_df.head(), use_container_width=True)

        if st.button("Score Batch"):
            records = batch_df.to_dict(orient="records")
            results = predictor.predict_batch(records, threshold=threshold)
            results_df = pd.DataFrame(results)

            for r in results:
                save_prediction(
                    r.get("customer_id") or "BATCH",
                    r["conversion_probability"],
                    r["conversion_prediction"],
                    r["model_version"],
                    source="streamlit_batch",
                )

            st.success(f"Scored {len(results_df)} customers")
            st.dataframe(results_df, use_container_width=True)

            likely = results_df["conversion_prediction"].sum()
            st.metric("Likely Converters", f"{likely} / {len(results_df)}")

            fig = px.histogram(
                results_df,
                x="conversion_probability",
                nbins=30,
                title="Conversion Probability Distribution",
                labels={"conversion_probability": "Probability"},
            )
            fig.add_vline(x=threshold, line_dash="dash", line_color="red", annotation_text="Threshold")
            st.plotly_chart(fig, use_container_width=True)

            st.download_button(
                "Download Results",
                results_df.to_csv(index=False),
                "batch_predictions.csv",
                "text/csv",
            )

# ── Model Insights ──────────────────────────────────────────────────────
with tab_insights:
    st.subheader("Top 8 Cross-Sell Predictors (Hypothesis Testing)")

    if TOP_FEATURES_PATH.exists():
        with open(TOP_FEATURES_PATH, encoding="utf-8") as f:
            top_data = json.load(f)

        top_features = top_data["top_features"]
        all_tests = pd.DataFrame(top_data["all_tests"])

        st.write("**Selected via chi-square (categorical) and independent t-test (numeric) at α = 0.05**")
        top_display = all_tests[all_tests["feature"].isin(top_features)].copy()
        top_display = top_display.set_index("feature").loc[top_features].reset_index()

        fig_top = px.bar(
            top_display,
            x="feature",
            y="effect_size",
            color="test_name",
            title="Top 8 Predictors — Effect Size",
            labels={"effect_size": "Effect Size", "feature": "Feature"},
        )
        st.plotly_chart(fig_top, use_container_width=True)
        st.dataframe(
            top_display[["feature", "feature_type", "test_name", "p_value", "effect_size", "significant"]],
            use_container_width=True,
        )

    st.subheader("XGBoost Feature Importance")
    if FEATURE_IMPORTANCE_PATH.exists():
        with open(FEATURE_IMPORTANCE_PATH, encoding="utf-8") as f:
            imp = pd.DataFrame(json.load(f)).head(10)
        fig_imp = px.bar(imp, x="importance", y="feature", orientation="h", title="Top Feature Importances")
        fig_imp.update_layout(yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(fig_imp, use_container_width=True)

    if METRICS_PATH.exists():
        with open(METRICS_PATH, encoding="utf-8") as f:
            m = json.load(f)
        if "roc_curve" in m:
            roc = m["roc_curve"]
            fig_roc = go.Figure()
            fig_roc.add_trace(go.Scatter(x=roc["fpr"], y=roc["tpr"], mode="lines", name=f"AUC = {m['auc_roc']:.3f}"))
            fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random", line={"dash": "dash"}))
            fig_roc.update_layout(
                title="ROC Curve (Test Set)",
                xaxis_title="False Positive Rate",
                yaxis_title="True Positive Rate",
            )
            st.plotly_chart(fig_roc, use_container_width=True)

# ── Prediction History ──────────────────────────────────────────────────
with tab_history:
    st.subheader("Recent Predictions (SQLite)")
    try:
        history = get_recent_predictions(limit=100)
        if history.empty:
            st.info("No predictions logged yet. Score a customer to populate history.")
        else:
            st.dataframe(history, use_container_width=True)

        meta = get_model_metadata()
        if not meta.empty:
            st.subheader("Model Training History")
            st.dataframe(meta, use_container_width=True)
    except Exception as exc:
        st.warning(f"Database not initialized: {exc}")
