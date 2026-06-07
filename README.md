# Health Insurance Cross-Sell Conversion Predictor

Predict which existing Bajaj Finserv customers are most likely to convert to **health insurance** cross-sell offers using machine learning.

## Highlights

- **380,000-record** class-imbalanced customer dataset (~8% conversion rate)
- **85–88% AUC-ROC** using **XGBoost** with **SMOTE** oversampling
- **Top 8 cross-sell predictors** identified via **chi-square** (categorical) and **independent t-test** (numeric) hypothesis testing
- **Streamlit dashboard** for interactive single & batch scoring
- **Flask REST API** for real-time integration
- **SQLite** database for customer records, prediction logs, and model metadata

## Tech Stack

| Component | Technology |
|-----------|------------|
| ML Model | XGBoost + SMOTE (imbalanced-learn) |
| Feature Selection | SciPy (chi-square, t-test) |
| Dashboard | Streamlit + Plotly |
| API | Flask + Flask-CORS |
| Database | SQLite |
| Language | Python 3.10+ |

## Project Structure

```
health-insurance-cross-sell-predictor/
├── app/
│   ├── streamlit_app.py      # Interactive dashboard
│   └── flask_api.py          # REST API
├── src/
│   ├── config.py             # Paths & hyperparameters
│   ├── generate_data.py      # 380K synthetic dataset generator
│   ├── feature_selection.py  # Chi-square & t-test ranking
│   ├── train_model.py        # XGBoost + SMOTE training
│   ├── predict.py            # Inference utilities
│   └── database.py           # SQLite layer
├── scripts/
│   └── setup_project.py      # One-command setup
├── notebooks/
│   └── 01_eda_and_training.ipynb
├── tests/
│   └── test_api.py
├── data/                     # Generated CSV & SQLite DB
└── models/                   # Trained model artifacts
```

## Quick Start

### 1. Clone & install

```bash
git clone https://github.com/froov30/health-insurance-cross-sell-predictor.git
cd health-insurance-cross-sell-predictor
python -m venv venv
venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

### 2. Generate data, train model, init DB

```bash
python scripts/setup_project.py
```

This will:
1. Generate 380K synthetic customer records
2. Run hypothesis testing to identify top 8 predictors
3. Train XGBoost with SMOTE and save model artifacts
4. Populate SQLite with sample customers and model metadata

### 3. Launch Streamlit dashboard

```bash
streamlit run app/streamlit_app.py
```

Opens in your browser at `http://localhost:8501`. See [Dashboard Guide](#dashboard-guide) below for usage.

### 4. Start Flask REST API

```bash
python app/flask_api.py
```

API runs at `http://localhost:5000`

## Dashboard Guide

The Streamlit app has four tabs and a sidebar for model metrics and threshold tuning.

### Sidebar

- **Model Performance** — AUC-ROC, Precision, Recall, F1, and dataset size from the latest training run
- **Conversion Threshold** — slider (0.1–0.9, default 0.5) that controls what counts as "Likely to Convert" across all scoring

### Tab 1: Single Customer

1. Fill in the customer form (pre-filled with a demo customer)
2. Click **Predict Conversion**
3. View the conversion probability, prediction label, and a gauge chart
4. Predictions are logged to SQLite automatically

### Tab 2: Batch Scoring

1. Download the sample CSV template (optional)
2. Upload a CSV with customer feature columns (same schema as the API — no target column needed)
3. Click **Score Batch**
4. Review the results table, likely-converter count, and probability histogram
5. Download results as `batch_predictions.csv`

### Tab 3: Model Insights

- **Top 8 predictors** from chi-square and t-test (bar chart + table)
- **XGBoost feature importance** (horizontal bar chart)
- **ROC curve** from the held-out test set

### Tab 4: Prediction History

- Recent predictions logged to SQLite (from dashboard and API)
- Model training history (metrics and top features per run)

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Service health check |
| GET | `/metrics` | Model performance metrics |
| GET | `/features` | Required feature schema + sample payload |
| POST | `/predict` | Score a single customer |
| POST | `/predict/batch` | Score multiple customers |

### Single prediction example

**Windows PowerShell** — `curl` is an alias for `Invoke-WebRequest` and does **not** support `-H`/`-d` flags. Use one of these:

```powershell
# Option A: PowerShell native (recommended)
Invoke-RestMethod -Uri http://localhost:5000/predict -Method POST -ContentType "application/json" -Body (Get-Content sample_payload.json -Raw)

# Option B: Real curl binary (note the .exe)
curl.exe -X POST http://localhost:5000/predict -H "Content-Type: application/json" -d "@sample_payload.json"

# Option C: Run all API tests
.\scripts\test_api.ps1
```

**Linux / macOS / Git Bash:**

```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d @sample_payload.json
```

```json
{
  "customer_id": "CUST0000001",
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
  "annual_income": 1200000.0
}
```

### Batch prediction example

```bash
curl -X POST http://localhost:5000/predict/batch \
  -H "Content-Type: application/json" \
  -d '{"customers": [{...}, {...}]}'
```

## Top Predictors (Hypothesis Testing)

Features are ranked using:
- **Chi-square test** for categorical variables (gender, region, policy type, etc.)
- **Independent t-test** for numeric variables (age, tenure, premium, etc.)

The top 8 statistically significant predictors are saved to `models/top_features.json` after training.

## Model Performance

Latest training results (380K records, 8% positive class):

| Metric | Value |
|--------|-------|
| **AUC-ROC** | **88.33%** |
| Accuracy | 92.54% |
| Precision | 56.42% |
| Recall | 29.47% |
| F1 Score | 38.72% |

Full metrics saved to `models/model_metrics.json`.

### Top 8 Predictors (Hypothesis Testing)

1. `policy_tenure_months` — t-test
2. `annual_income` — t-test
3. `chronic_condition_flag` — chi-square
4. `premium_amount` — t-test
5. `hospital_visits_last_year` — t-test
6. `wellness_program_enrolled` — chi-square
7. `income_bracket` — chi-square
8. `existing_policy_type` — chi-square

## Running Tests

```bash
pytest tests/ -v
```

## Data Note

This project uses **synthetic data** designed to mimic real health insurance cross-sell patterns (chronic conditions, hospital visits, wellness enrollment, income, etc.). For production use, replace with anonymized Bajaj Finserv customer data and retrain.

## Author

Built as a portfolio project for Data Science roles in insurance/fintech.

## License

MIT
