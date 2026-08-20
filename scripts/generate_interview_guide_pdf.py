"""Generate comprehensive interview preparation PDF for the cross-sell project."""
from __future__ import annotations

import unicodedata
from datetime import date
from pathlib import Path

from fpdf import FPDF


def _sanitize(text: str) -> str:
    """Make text safe for Helvetica / latin-1 in FPDF."""
    text = text.replace("\u2014", "-").replace("\u2013", "-")
    text = text.replace("\u2018", "'").replace("\u2019", "'")
    text = text.replace("\u201c", '"').replace("\u201d", '"')
    text = unicodedata.normalize("NFKD", text)
    return text.encode("latin-1", "replace").decode("latin-1")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_PATH = PROJECT_ROOT / "docs" / "Bajaj_Finserv_Interview_Guide_Health_Insurance_Cross_Sell.pdf"


class InterviewGuidePDF(FPDF):
    def header(self):
        if self.page_no() > 1:
            self.set_font("Helvetica", "I", 8)
            self.set_text_color(100, 100, 100)
            self.cell(0, 8, "Health Insurance Cross-Sell Predictor | Interview Guide", align="C")
            self.ln(4)

    def footer(self):
        self.set_y(-12)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(120, 120, 120)
        self.cell(0, 8, f"Page {self.page_no()}", align="C")

    def section_title(self, title: str) -> None:
        self.ln(4)
        self.set_font("Helvetica", "B", 14)
        self.set_text_color(20, 60, 120)
        self.multi_cell(0, 8, _sanitize(title))
        self.set_text_color(0, 0, 0)
        self.ln(2)

    def sub_title(self, title: str) -> None:
        self.ln(2)
        self.set_font("Helvetica", "B", 11)
        self.set_text_color(40, 40, 40)
        self.multi_cell(0, 6, _sanitize(title))
        self.set_text_color(0, 0, 0)

    def body(self, text: str) -> None:
        self.set_font("Helvetica", "", 10)
        self.multi_cell(0, 5.5, _sanitize(text))
        self.ln(1)

    def bullet(self, text: str) -> None:
        self.set_font("Helvetica", "", 10)
        self.multi_cell(0, 5.5, _sanitize(f"  -  {text}"))

    def qa(self, question: str, answer: str) -> None:
        self.sub_title(f"Q: {question}")
        self.body(f"A: {answer}")
        self.ln(1)


def build_pdf() -> Path:
    pdf = InterviewGuidePDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    # Cover
    pdf.set_font("Helvetica", "B", 22)
    pdf.ln(20)
    pdf.multi_cell(0, 10, "Health Insurance Cross-Sell\nConversion Predictor", align="C")
    pdf.ln(6)
    pdf.set_font("Helvetica", "", 13)
    pdf.multi_cell(
        0,
        7,
        "Complete Project Guide for Bajaj Finserv\nData Science Interview Preparation",
        align="C",
    )
    pdf.ln(10)
    pdf.set_font("Helvetica", "", 11)
    pdf.multi_cell(
        0,
        6,
        "Tech Stack: Python | XGBoost | SMOTE | Streamlit | Flask | SQLite\n"
        "GitHub: github.com/froov30/health-insurance-cross-sell-predictor",
        align="C",
    )
    pdf.ln(20)
    pdf.set_font("Helvetica", "I", 10)
    pdf.cell(0, 6, f"Generated: {date.today().strftime('%B %d, %Y')}", align="C")

    sections = get_sections()
    for section in sections:
        pdf.add_page()
        pdf.section_title(section["title"])
        for block in section.get("blocks", []):
            kind = block["type"]
            if kind == "body":
                pdf.body(block["text"])
            elif kind == "subtitle":
                pdf.sub_title(block["text"])
            elif kind == "bullet":
                for item in block["items"]:
                    pdf.bullet(item)
                pdf.ln(1)
            elif kind == "qa":
                for item in block["items"]:
                    pdf.qa(item["q"], item["a"])

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    pdf.output(str(OUTPUT_PATH))
    return OUTPUT_PATH


def get_sections() -> list[dict]:
    return [
        {
            "title": "1. Executive Summary",
            "blocks": [
                {
                    "type": "body",
                    "text": (
                        "This project predicts which existing insurance/financial services customers are most likely "
                        "to purchase health insurance when offered a cross-sell campaign. It is framed for Bajaj Finserv "
                        "Health, where identifying high-propensity customers reduces marketing cost and improves conversion."
                    ),
                },
                {"type": "subtitle", "text": "Problem Type"},
                {
                    "type": "body",
                    "text": (
                        "Binary classification: target variable health_insurance_purchased (1 = converted, 0 = not). "
                        "Severe class imbalance: only 8% of 380,000 customers convert."
                    ),
                },
                {"type": "subtitle", "text": "Key Results"},
                {
                    "type": "bullet",
                    "items": [
                        "AUC-ROC: 88.33% on held-out test set (20% stratified split)",
                        "Accuracy: 92.54% | Precision: 56.42% | Recall: 29.47% | F1: 38.72%",
                        "Top 8 predictors identified via chi-square and independent t-test (alpha = 0.05)",
                        "Deployed via Streamlit dashboard and Flask REST API with SQLite audit logging",
                    ],
                },
                {"type": "subtitle", "text": "One-Line Pitch (use in interview)"},
                {
                    "type": "body",
                    "text": (
                        '"I built an end-to-end cross-sell conversion model on 380K imbalanced customer records, "
                        "used statistical hypothesis testing to identify key drivers, trained XGBoost with SMOTE achieving "
                        '88% AUC, and deployed it as a Streamlit app and Flask API for real-time scoring."'
                    ),
                },
            ],
        },
        {
            "title": "2. Business Context (Bajaj Finserv)",
            "blocks": [
                {
                    "type": "body",
                    "text": (
                        "Bajaj Finserv operates across lending, insurance, and wealth. Cross-selling health insurance "
                        "to existing customers (who already hold life, motor, or other products) is cheaper than "
                        "acquiring new customers. A data science model helps prioritize whom to call, email, or target "
                        "in digital campaigns."
                    ),
                },
                {"type": "subtitle", "text": "Business Value"},
                {
                    "type": "bullet",
                    "items": [
                        "Reduce wasted outreach on low-propensity customers",
                        "Increase campaign ROI by focusing on top deciles of predicted probability",
                        "Explain WHY certain customers convert (regulatory and business trust)",
                        "Enable API integration with CRM / marketing automation tools",
                    ],
                },
                {"type": "subtitle", "text": "How You Would Position This at Bajaj"},
                {
                    "type": "body",
                    "text": (
                        "Be honest: data is synthetic, designed to mirror health-insurance cross-sell signals "
                        "(chronic conditions, hospital visits, wellness enrollment, tenure, income). The pipeline "
                        "architecture is production-ready; swapping in real anonymized Bajaj customer data requires "
                        "only retraining, not redesign."
                    ),
                },
            ],
        },
        {
            "title": "3. Dataset & Features",
            "blocks": [
                {"type": "subtitle", "text": "Dataset"},
                {
                    "type": "bullet",
                    "items": [
                        "380,000 customer records (synthetic, generated locally)",
                        "Positive class rate: 8% (30,400 converters, 349,600 non-converters)",
                        "Stored in data/customer_cross_sell.csv",
                        "NOT from Kaggle; engineered for portfolio demonstration",
                    ],
                },
                {"type": "subtitle", "text": "Numeric Features (10)"},
                {
                    "type": "bullet",
                    "items": [
                        "customer_age, policy_tenure_months, premium_amount",
                        "claim_history_count, family_size, digital_engagement_score",
                        "hospital_visits_last_year, previous_cross_sell_attempts",
                        "customer_satisfaction_score, annual_income",
                    ],
                },
                {"type": "subtitle", "text": "Categorical Features (8)"},
                {
                    "type": "bullet",
                    "items": [
                        "gender, region, existing_policy_type, chronic_condition_flag",
                        "income_bracket, wellness_program_enrolled, payment_mode, credit_score_band",
                    ],
                },
                {"type": "subtitle", "text": "How Synthetic Target Was Created"},
                {
                    "type": "body",
                    "text": (
                        "A latent logit model assigns conversion probability using realistic drivers: chronic conditions, "
                        "hospital visits, wellness enrollment, income, credit score, policy tenure, etc. Gaussian noise "
                        "is added. The top 8% by probability are labeled positive, ensuring class imbalance."
                    ),
                },
            ],
        },
        {
            "title": "4. End-to-End Pipeline",
            "blocks": [
                {
                    "type": "body",
                    "text": "Run everything with: python scripts/setup_project.py",
                },
                {
                    "type": "bullet",
                    "items": [
                        "Step 1: generate_data.py creates 380K CSV",
                        "Step 2: feature_selection.py runs chi-square and t-tests, saves top 8 to models/top_features.json",
                        "Step 3: train_model.py preprocesses, applies SMOTE on train set, trains XGBoost, evaluates",
                        "Step 4: Saves model (.pkl), metrics (.json), feature importance, loads 5K rows into SQLite",
                        "Step 5: Streamlit (app/streamlit_app.py) and Flask (app/flask_api.py) load model for inference",
                    ],
                },
                {"type": "subtitle", "text": "Train/Test Split"},
                {
                    "type": "body",
                    "text": (
                        "80/20 stratified split (random_state=42). Train: 304,000 | Test: 76,000. "
                        "Stratify preserves 8% positive rate in both sets. SMOTE is applied ONLY on training data "
                        "inside the pipeline; test set is never oversampled (prevents data leakage)."
                    ),
                },
            ],
        },
        {
            "title": "5. Feature Selection (Hypothesis Testing)",
            "blocks": [
                {
                    "type": "body",
                    "text": (
                        "Before modeling, all 18 features are statistically tested against the target. "
                        "This provides interpretability independent of the black-box model."
                    ),
                },
                {"type": "subtitle", "text": "Independent T-Test (Numeric Features)"},
                {
                    "type": "body",
                    "text": (
                        "Compares mean of each numeric feature between converters (y=1) and non-converters (y=0). "
                        "Uses Welch's t-test (equal_var=False). Effect size: Cohen's d. "
                        "Null hypothesis: no difference in means. Reject if p-value < 0.05."
                    ),
                },
                {"type": "subtitle", "text": "Chi-Square Test (Categorical Features)"},
                {
                    "type": "body",
                    "text": (
                        "Builds contingency table (feature category x target). Tests independence between feature "
                        "and conversion. Effect size: Cramer's V. Reject independence if p < 0.05."
                    ),
                },
                {"type": "subtitle", "text": "Ranking & Top 8 Predictors"},
                {
                    "type": "bullet",
                    "items": [
                        "1. policy_tenure_months (t-test, Cohen's d = 0.35)",
                        "2. annual_income (t-test)",
                        "3. chronic_condition_flag (chi-square)",
                        "4. premium_amount (t-test)",
                        "5. hospital_visits_last_year (t-test)",
                        "6. wellness_program_enrolled (chi-square)",
                        "7. income_bracket (chi-square)",
                        "8. existing_policy_type (chi-square)",
                    ],
                },
                {
                    "type": "body",
                    "text": (
                        "Note: Feature selection results are used for explanation/reporting. The XGBoost model "
                        "is trained on ALL 18 features, not just the top 8."
                    ),
                },
            ],
        },
        {
            "title": "6. Modeling: XGBoost + SMOTE",
            "blocks": [
                {"type": "subtitle", "text": "Why XGBoost?"},
                {
                    "type": "bullet",
                    "items": [
                        "State-of-the-art for tabular/structured data",
                        "Handles non-linear relationships and feature interactions",
                        "Built-in regularization (gamma, alpha, lambda)",
                        "Fast training on large datasets with tree_method='hist'",
                    ],
                },
                {"type": "subtitle", "text": "Why SMOTE?"},
                {
                    "type": "body",
                    "text": (
                        "With 8% positives, a naive model predicts 'no conversion' for everyone and still gets "
                        "92% accuracy. SMOTE (Synthetic Minority Over-sampling Technique) creates synthetic "
                        "minority samples by interpolating between nearest neighbors in feature space. This balances "
                        "classes during training so the model learns converter patterns."
                    ),
                },
                {"type": "subtitle", "text": "Preprocessing Pipeline"},
                {
                    "type": "bullet",
                    "items": [
                        "Numeric: StandardScaler (zero mean, unit variance)",
                        "Categorical: OneHotEncoder (handle_unknown='ignore')",
                        "Combined via sklearn ColumnTransformer",
                    ],
                },
                {"type": "subtitle", "text": "XGBoost Hyperparameters"},
                {
                    "type": "bullet",
                    "items": [
                        "n_estimators=220, max_depth=5, learning_rate=0.07",
                        "subsample=0.82, colsample_bytree=0.80",
                        "min_child_weight=4, gamma=0.15",
                        "reg_alpha=0.2, reg_lambda=1.2",
                        "eval_metric='auc', random_state=42",
                    ],
                },
                {"type": "subtitle", "text": "Full Pipeline Order"},
                {
                    "type": "body",
                    "text": "Preprocessor -> SMOTE -> XGBoostClassifier (imbalanced-learn Pipeline)",
                },
            ],
        },
        {
            "title": "7. Evaluation Metrics & Interpretation",
            "blocks": [
                {"type": "subtitle", "text": "Why AUC-ROC is Primary Metric"},
                {
                    "type": "body",
                    "text": (
                        "AUC-ROC measures ranking ability: can the model rank converters above non-converters? "
                        "It is threshold-independent and robust to class imbalance. 0.5 = random; 0.88 = strong separation."
                    ),
                },
                {"type": "subtitle", "text": "Test Set Results (threshold = 0.5)"},
                {
                    "type": "bullet",
                    "items": [
                        "AUC-ROC: 88.33%",
                        "Accuracy: 92.54% (misleading alone due to imbalance)",
                        "Precision: 56.42% (of predicted converters, 56% actually convert)",
                        "Recall: 29.47% (catches only 30% of all actual converters)",
                        "F1: 38.72%",
                        "Class 0 recall: 98% | Class 1 recall: 29%",
                    ],
                },
                {"type": "subtitle", "text": "Precision-Recall Tradeoff"},
                {
                    "type": "body",
                    "text": (
                        "At default threshold 0.5, model is conservative on positives. For marketing, you may LOWER "
                        "the threshold (e.g. 0.3) to catch more converters (higher recall) at cost of more false "
                        "positives. Streamlit sidebar and API accept custom threshold parameter."
                    ),
                },
                {"type": "subtitle", "text": "If Asked: Why Not Just Use Accuracy?"},
                {
                    "type": "body",
                    "text": (
                        "A dumb model predicting all zeros gets 92% accuracy but 0% recall on converters. "
                        "Accuracy is inappropriate for imbalanced classification."
                    ),
                },
            ],
        },
        {
            "title": "8. Tech Stack Deep Dive",
            "blocks": [
                {"type": "subtitle", "text": "Python & Libraries"},
                {
                    "type": "bullet",
                    "items": [
                        "pandas/numpy: data manipulation",
                        "scikit-learn: preprocessing, metrics, train_test_split, ColumnTransformer",
                        "xgboost: gradient boosted trees classifier",
                        "imbalanced-learn: SMOTE and pipeline integration",
                        "scipy.stats: chi-square and t-test",
                        "joblib: model serialization (.pkl)",
                        "matplotlib/seaborn/plotly: visualization (notebook + Streamlit)",
                    ],
                },
                {"type": "subtitle", "text": "Streamlit Dashboard"},
                {
                    "type": "body",
                    "text": (
                        "Interactive web UI at localhost:8501. Loads CrossSellPredictor (cached). "
                        "Four tabs: Single Customer (form + gauge chart), Batch Scoring (CSV upload), "
                        "Model Insights (hypothesis tests, feature importance, ROC curve), "
                        "Prediction History (SQLite logs). Sidebar shows live metrics and threshold slider."
                    ),
                },
                {"type": "subtitle", "text": "Flask REST API"},
                {
                    "type": "body",
                    "text": (
                        "Production-style API at localhost:5000. Endpoints: GET /health, GET /metrics, "
                        "GET /features, POST /predict (single), POST /predict/batch. "
                        "Validates all 18 required features. Returns conversion_probability, "
                        "conversion_prediction, conversion_label. CORS enabled for frontend integration."
                    ),
                },
                {"type": "subtitle", "text": "SQLite Database"},
                {
                    "type": "body",
                    "text": (
                        "Three tables: customers (5K sample), predictions (audit log of every score), "
                        "model_metadata (training metrics per version). Enables traceability: who was scored, "
                        "when, what probability, which source (streamlit/api)."
                    ),
                },
            ],
        },
        {
            "title": "9. Usage Guide",
            "blocks": [
                {"type": "subtitle", "text": "Setup (First Time)"},
                {
                    "type": "bullet",
                    "items": [
                        "git clone https://github.com/froov30/health-insurance-cross-sell-predictor.git",
                        "python -m venv venv && venv\\Scripts\\activate",
                        "pip install -r requirements.txt",
                        "python scripts/setup_project.py  (~1-2 minutes)",
                    ],
                },
                {"type": "subtitle", "text": "Run Dashboard"},
                {
                    "type": "body",
                    "text": "streamlit run app/streamlit_app.py -> open http://localhost:8501",
                },
                {"type": "subtitle", "text": "Run API"},
                {
                    "type": "body",
                    "text": "python app/flask_api.py -> API at http://localhost:5000",
                },
                {"type": "subtitle", "text": "Test API (Windows PowerShell)"},
                {
                    "type": "body",
                    "text": (
                        "Do NOT use curl -H (PowerShell alias issue). Use: .\\scripts\\test_api.ps1 "
                        "OR Invoke-RestMethod -Uri http://localhost:5000/predict -Method POST "
                        "-ContentType application/json -Body (Get-Content sample_payload.json -Raw)"
                    ),
                },
            ],
        },
        {
            "title": "10. Architecture & Code Map",
            "blocks": [
                {
                    "type": "bullet",
                    "items": [
                        "src/config.py - paths, feature lists, hyperparameters",
                        "src/generate_data.py - synthetic 380K dataset",
                        "src/feature_selection.py - chi-square, t-test, top 8 ranking",
                        "src/train_model.py - full training pipeline",
                        "src/predict.py - CrossSellPredictor inference class",
                        "src/database.py - SQLite CRUD operations",
                        "app/streamlit_app.py - dashboard UI",
                        "app/flask_api.py - REST endpoints",
                        "models/xgboost_cross_sell.pkl - saved full pipeline",
                        "models/model_metrics.json - evaluation results",
                    ],
                },
                {"type": "subtitle", "text": "Inference Flow"},
                {
                    "type": "body",
                    "text": (
                        "Input: dict with 18 features -> DataFrame -> pipeline.predict_proba()[:,1] "
                        "-> compare to threshold -> return probability + binary label -> log to SQLite."
                    ),
                },
            ],
        },
        {
            "title": "11. Interview Q&A — Business & Problem",
            "blocks": [
                {
                    "type": "qa",
                    "items": [
                        {
                            "q": "What problem does this solve?",
                            "a": "Predicts which existing customers will buy health insurance on cross-sell, "
                            "so marketing targets high-propensity customers instead of everyone.",
                        },
                        {
                            "q": "Why is this hard?",
                            "a": "Only 8% convert — severe class imbalance. A naive model achieves high accuracy "
                            "but zero business value.",
                        },
                        {
                            "q": "What is cross-sell vs upsell?",
                            "a": "Cross-sell: sell a different product (health insurance to life policy holder). "
                            "Upsell: sell a higher tier of same product.",
                        },
                        {
                            "q": "How would this integrate at Bajaj?",
                            "a": "Flask API scores customers from CRM in real-time; top deciles feed call center "
                            "or digital campaigns. Streamlit for analysts to explore and validate.",
                        },
                        {
                            "q": "Is the data real?",
                            "a": "Synthetic, designed to mimic insurance cross-sell patterns. Pipeline is "
                            "production-ready for real anonymized data.",
                        },
                    ],
                }
            ],
        },
        {
            "title": "12. Interview Q&A — Data & Features",
            "blocks": [
                {
                    "type": "qa",
                    "items": [
                        {
                            "q": "Why 380K records?",
                            "a": "Large enough to train robust tree models, simulate enterprise scale, "
                            "and match resume claim. Train/test split still leaves 76K test samples.",
                        },
                        {
                            "q": "Why these features?",
                            "a": "Chosen for health insurance relevance: chronic conditions, hospital visits, "
                            "wellness programs, income, tenure — signals of health need and ability to pay.",
                        },
                        {
                            "q": "How did you handle missing values?",
                            "a": "Synthetic data has no missing values. In production: imputation, "
                            "missing indicators, or domain-specific defaults.",
                        },
                        {
                            "q": "Did you use the top 8 features only for modeling?",
                            "a": "No. Top 8 from hypothesis testing are for interpretation. "
                            "XGBoost trains on all 18 features.",
                        },
                        {
                            "q": "What is the target variable?",
                            "a": "health_insurance_purchased: binary 1/0 indicating cross-sell conversion.",
                        },
                    ],
                }
            ],
        },
        {
            "title": "13. Interview Q&A — ML & Statistics",
            "blocks": [
                {
                    "type": "qa",
                    "items": [
                        {
                            "q": "Why XGBoost over logistic regression?",
                            "a": "Non-linear relationships, automatic feature interactions, "
                            "strong performance on tabular data. Logistic regression could be baseline.",
                        },
                        {
                            "q": "What is SMOTE and why use it?",
                            "a": "Creates synthetic minority class samples. Prevents model from ignoring "
                            "rare positive class. Applied only on training data.",
                        },
                        {
                            "q": "SMOTE vs class weights?",
                            "a": "SMOTE adds synthetic samples; class weights penalize misclassification "
                            "of minority. Both address imbalance; SMOTE was chosen for this project.",
                        },
                        {
                            "q": "Explain chi-square test here.",
                            "a": "Tests if categorical feature distribution differs between converters "
                            "and non-converters. Low p-value means feature is associated with conversion.",
                        },
                        {
                            "q": "Explain t-test here.",
                            "a": "Tests if mean of numeric feature differs between two groups. "
                            "Cohen's d measures practical effect size.",
                        },
                        {
                            "q": "What is data leakage and how did you avoid it?",
                            "a": "SMOTE only on train set. Test set never seen during training or oversampling. "
                            "Stratified split preserves class ratio.",
                        },
                        {
                            "q": "Why is recall low (29%)?",
                            "a": "Default threshold 0.5 with imbalanced data favors precision over recall. "
                            "Lower threshold or cost-sensitive learning can improve recall for campaigns.",
                        },
                    ],
                }
            ],
        },
        {
            "title": "14. Interview Q&A — Deployment & Tech",
            "blocks": [
                {
                    "type": "qa",
                    "items": [
                        {
                            "q": "Why Streamlit AND Flask?",
                            "a": "Streamlit for human analysts and demos. Flask for system integration "
                            "(CRM, batch jobs, mobile apps). Different consumers, same model.",
                        },
                        {
                            "q": "Why SQLite?",
                            "a": "Lightweight, zero-config audit trail for predictions and model metadata. "
                            "Production would use PostgreSQL or cloud warehouse.",
                        },
                        {
                            "q": "How is the model saved and loaded?",
                            "a": "Full sklearn/imblearn pipeline serialized via joblib to .pkl. "
                            "CrossSellPredictor loads it at startup.",
                        },
                        {
                            "q": "What does POST /predict return?",
                            "a": "customer_id, conversion_probability (0-1), conversion_prediction (0/1), "
                            "conversion_label, model_version, threshold.",
                        },
                        {
                            "q": "How would you deploy to production?",
                            "a": "Containerize Flask with Docker, deploy on AWS/GCP, use MLflow for model "
                            "versioning, schedule batch scoring, monitor drift and AUC over time.",
                        },
                    ],
                }
            ],
        },
        {
            "title": "15. Limitations & Future Work",
            "blocks": [
                {
                    "type": "bullet",
                    "items": [
                        "Synthetic data — metrics may not generalize to real Bajaj customers",
                        "No hyperparameter tuning via cross-validation (fixed params)",
                        "No SHAP/LIME explainability per individual prediction",
                        "No A/B test or uplift modeling (causal impact of campaign)",
                        "No model monitoring or drift detection in production",
                        "Recall at 0.5 threshold is low — needs threshold tuning for business KPI",
                    ],
                },
                {"type": "subtitle", "text": "Improvements to Mention"},
                {
                    "type": "bullet",
                    "items": [
                        "SHAP values for per-customer explanations (regulatory compliance)",
                        "Optuna/GridSearch for hyperparameter optimization",
                        "Calibration (Platt scaling) for reliable probabilities",
                        "Champion/challenger model A/B testing",
                        "Real-time feature store integration",
                        "Fairness audit across gender, region, income",
                    ],
                },
            ],
        },
        {
            "title": "16. Demo Script for Interview",
            "blocks": [
                {"type": "subtitle", "text": "5-Minute Live Demo Flow"},
                {
                    "type": "bullet",
                    "items": [
                        "1. Show GitHub repo structure (30 sec)",
                        "2. Open Streamlit -> Model Insights tab -> ROC curve + top 8 predictors (1 min)",
                        "3. Single Customer tab -> change chronic_condition to Yes -> predict -> show gauge (1 min)",
                        "4. Show Flask /metrics and POST /predict with sample_payload.json (1 min)",
                        "5. Explain business: target top 20% probability customers for campaigns (1 min)",
                    ],
                },
                {"type": "subtitle", "text": "Closing Statement"},
                {
                    "type": "body",
                    "text": (
                        "This project demonstrates the full data science lifecycle: problem framing, "
                        "feature engineering, statistical analysis, imbalanced classification, model evaluation, "
                        "and deployment. I am ready to adapt this pipeline to Bajaj Finserv Health's real customer "
                        "data and business constraints."
                    ),
                },
            ],
        },
    ]


if __name__ == "__main__":
    path = build_pdf()
    print(f"PDF generated: {path}")
