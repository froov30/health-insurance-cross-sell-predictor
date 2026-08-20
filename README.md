<p align="center">
  <h1 align="center">🏥 Health Insurance Cross-Sell Conversion Predictor</h1>
  <p align="center">
    <strong>Production-grade ML pipeline and interactive dashboard scoring cross-sell conversion propensity.</strong>
  </p>
  <p align="center">
    <img src="https://img.shields.io/badge/Python-3.10%2B-blue.svg" alt="Python 3.10+">
    <img src="https://img.shields.io/badge/XGBoost-2.0%2B-orange.svg" alt="XGBoost 2.0+">
    <img src="https://img.shields.io/badge/Database-SQLite-lightgrey.svg" alt="SQLite">
    <img src="https://img.shields.io/badge/UI-Streamlit-red.svg" alt="Streamlit">
    <img src="https://img.shields.io/badge/API-Flask-green.svg" alt="Flask API">
    <img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License MIT">
  </p>
</p>

---

## 🎬 Demo

> **Interactive Conversion Scoring Dashboard**
> *Single customer scoring, batch inference, statistical feature rankings, and SQLite prediction log.*

```
 ┌──────────────────────────────────────────────────────────────────────────┐
 │  Conversion Score: 87.9%   [ Liked to Convert ]                         │
 │  Gauge: [██████████████████████████████████████████░░░░░░]               │
 └──────────────────────────────────────────────────────────────────────────┘
```

---

## 📊 Key Pillars

| Pillar | What It Proves | Key Files |
|--------|----------------|-----------|
| **Statistical Feature Selection** | Chi-square & independent t-test feature ranking independent of black-box model | [`src/feature_selection.py`](src/feature_selection.py) |
| **Imbalanced Classification** | SMOTE oversampling combined with XGBoost achieves 88%+ AUC-ROC on 8% target class | [`src/train_model.py`](src/train_model.py) |
| **Layered Architecture** | Clean separation between UI, REST API, data access gateway, and domain logic | [`src/db_connection.py`](src/db_connection.py), [`src/models.py`](src/models.py) |
| **Audit Log Persistence** | Parameterised query execution logging predictions to SQLite audit trail | [`database/schema.sql`](database/schema.sql), [`database/sample_data.sql`](database/sample_data.sql) |

---

## 🏗️ Architecture Diagram

```mermaid
block-beta
    columns 3

    block:presentation["Presentation Layer"]:3
        streamlit["Streamlit Dashboard<br/>app/streamlit_app.py"]
        flask["Flask REST API<br/>api/flask_api.py"]
    end

    space:3

    block:service["Service Layer (src/)"]:3
        predict["predict.py<br/>Inference Engine"]
        train["train_model.py<br/>Training Pipeline"]
        feature["feature_selection.py<br/>Hypothesis Testing"]
    end

    space:3

    block:data["Data Access Layer"]:3
        dbconn["db_connection.py<br/>SQLite Gateway"]
        config["config.py<br/>Configuration"]
        models["models.py<br/>Dataclasses"]
    end

    space:3

    block:storage["Storage Layer"]:3
        sqlite["SQLite<br/>data/cross_sell.db"]
        csv["CSV Dataset<br/>data/customer_cross_sell.csv"]
        pkl["Model Artifacts<br/>models/*.pkl, *.json"]
    end

    streamlit --> predict
    flask --> predict
    predict --> dbconn
    train --> dbconn
    train --> feature
    dbconn --> sqlite
    train --> pkl
```

---

## 📂 Project Structure

```
health-insurance-cross-sell-predictor/
├── .github/
│   └── workflows/
│       └── ci.yml               # CI/CD pipeline running test matrix across Python versions
├── app/
│   ├── __init__.py              # App package docstring
│   └── streamlit_app.py         # Streamlit interactive UI dashboard
├── api/
│   ├── __init__.py              # API package docstring
│   └── flask_api.py             # Flask REST API endpoints for scoring
├── database/
│   ├── schema.sql               # 3NF DDL table definitions with normalisation comments
│   └── sample_data.sql          # Seed data insertions in strict FK dependency order
├── src/
│   ├── __init__.py              # Package init exporting __version__
│   ├── config.py                # Single source of truth for all paths and parameters
│   ├── db_connection.py         # Data access gateway — sole importer of sqlite3
│   ├── models.py                # Dataclasses mapping 1-to-1 with database tables
│   ├── feature_selection.py     # Chi-square and t-test statistical hypothesis testing
│   ├── generate_data.py         # Synthetic customer dataset generator (~380K records)
│   ├── train_model.py           # XGBoost + SMOTE training pipeline
│   └── predict.py               # Inference service for single and batch predictions
├── tests/
│   ├── __init__.py              # Test suite init docstring
│   ├── test_api_endpoints.py    # Endpoint contract test suite
│   ├── test_prediction_accuracy.py # Inference accuracy & propensity validation
│   └── test_feature_selection.py # Hypothesis testing statistical proof suite
├── docs/
│   ├── ARCHITECTURE.md          # Comprehensive architecture diagrams & design decisions
│   ├── ORIGINAL_REQUEST.md      # Original project specification brief
│   └── sample_payload.json      # Sample API JSON request payload
├── notebooks/
│   └── 01_eda_and_training.ipynb # Exploratory data analysis notebook
├── run_setup.py                 # One-command bootstrap script
├── requirements.txt             # Grouped dependencies with minimum version bounds
├── CONTRIBUTING.md              # Contributor onboarding & style guide
├── LICENSE                      # MIT license file
└── .gitignore                   # Workspace & build exclusion rules
```

---

## 🚀 Quick Start

Follow these steps to setup and run the project from a fresh clone:

1. **Clone the repository**:
   ```bash
   git clone https://github.com/your-username/health-insurance-cross-sell-predictor.git
   cd health-insurance-cross-sell-predictor
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Run bootstrap setup**:
   ```bash
   python run_setup.py
   ```

4. **Launch Streamlit Dashboard**:
   ```bash
   streamlit run app/streamlit_app.py
   ```

5. **Launch Flask REST API**:
   ```bash
   python api/flask_api.py
   ```

---

## 🔍 Feature Walkthrough

### 1. Single Customer Scoring
Form-based UI to input customer attributes (age, policy tenure, income, claim history, digital engagement) and receive instant conversion probability, binary decision label, and visual gauge chart.

### 2. Batch Scoring
Upload CSV containing customer records for high-throughput batch scoring, histogram distribution visualization, and downloadable CSV prediction results.

### 3. Model Insights
Visual breakdown of the Top 8 Predictors selected via independent t-test (numeric) and chi-square (categorical) hypothesis testing, along with XGBoost feature importance rankings and ROC curve.

### 4. Prediction History
Live audit trail rendering predictions stored in the local SQLite database alongside model version training metadata.

---

## 🔌 API Reference

<details>
<summary>Click to expand API Endpoint Reference</summary>

| Method | Path | Description | Payload Example |
|--------|------|-------------|-----------------|
| `GET` | `/health` | Service health status check | N/A |
| `GET` | `/metrics` | Model performance metrics & AUC | N/A |
| `GET` | `/features` | Feature schema & default customer | N/A |
| `POST` | `/predict` | Score single customer | `{"customer_id": "CUST001", "customer_age": 42, ...}` |
| `POST` | `/predict/batch` | Score multiple customers | `{"customers": [{...}, {...}]}` |

</details>

---

## 🧪 Testing

Run the complete automated test suite:

```bash
pytest tests/ -v
```

What the tests prove:
- **`test_api_endpoints.py`**: Proves health checks, feature listing, single prediction, batch scoring, and invalid payload handling.
- **`test_prediction_accuracy.py`**: Proves model pipeline loading, probability output bounds [0, 1], binary output validity, and risk-profile propensity ordering.
- **`test_feature_selection.py`**: Proves t-test and chi-square statistical execution, p-value boundaries, effect size calculation, and feature ranking logic.

---

## 🛠️ Setup Details

<details>
<summary>Platform-Specific Setup & Troubleshooting</summary>

### Windows Setup
If running in PowerShell, ensure execution policy permits script activation:
```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

### Common Errors

**Error: Model file not found**
```
FileNotFoundError: Model not found at models/xgboost_cross_sell.pkl
```
*Fix*: Run `python run_setup.py` to generate data and train the model.

</details>

---

## 🗄️ ER Diagram

```mermaid
erDiagram
    customers {
        TEXT customer_id PK
        INTEGER customer_age
        TEXT gender
        TEXT region
        TEXT existing_policy_type
        INTEGER policy_tenure_months
        REAL premium_amount
        INTEGER claim_history_count
        TEXT chronic_condition_flag
        INTEGER family_size
        TEXT income_bracket
        REAL digital_engagement_score
        INTEGER hospital_visits_last_year
        TEXT wellness_program_enrolled
        TEXT payment_mode
        TEXT credit_score_band
        INTEGER previous_cross_sell_attempts
        REAL customer_satisfaction_score
        REAL annual_income
        INTEGER health_insurance_purchased
        TEXT created_at
    }

    predictions {
        INTEGER id PK
        TEXT customer_id FK
        REAL conversion_probability
        INTEGER conversion_prediction
        TEXT model_version
        TEXT source
        TEXT created_at
    }

    model_metadata {
        INTEGER id PK
        TEXT model_version
        REAL auc_roc
        REAL accuracy
        REAL precision_score
        REAL recall
        REAL f1_score
        TEXT top_features
        TEXT trained_at
        TEXT notes
    }

    customers ||--o{ predictions : "scored by"
    model_metadata ||--o{ predictions : "produced by"
```

---

## 📜 License

This project is licensed under the [MIT License](LICENSE).

---

<p align="center">
  <sub>Crafted with precision for machine learning portfolio excellence.</sub>
</p>
