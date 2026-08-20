# Original Request

## Project Brief

Build an end-to-end **health insurance cross-sell conversion predictor** for portfolio demonstration, framed for Bajaj Finserv Health.

### Requirements

1. **Dataset**: Generate ~380,000 synthetic customer records with ~8% conversion rate (class-imbalanced)
2. **Feature Selection**: Use statistical hypothesis testing (chi-square for categorical, t-test for numeric) to identify top predictors
3. **Model**: Train XGBoost with SMOTE oversampling to handle class imbalance
4. **Target AUC-ROC**: 85–88%
5. **Dashboard**: Streamlit app with single-customer scoring, batch scoring, model insights, and prediction history
6. **API**: Flask REST API with `/health`, `/metrics`, `/features`, `/predict`, `/predict/batch` endpoints
7. **Database**: SQLite for customer records, prediction audit log, and model metadata
8. **One-command setup**: Bootstrap script that generates data, trains model, and initialises database

### Tech Stack

- Python 3.10+
- XGBoost + imbalanced-learn (SMOTE)
- scikit-learn (preprocessing, metrics)
- SciPy (hypothesis testing)
- Streamlit + Plotly (dashboard)
- Flask + Flask-CORS (API)
- SQLite (database)
- pytest (testing)

### Business Context

Bajaj Finserv operates across lending, insurance, and wealth. Cross-selling health insurance to existing customers (life, motor, home, travel) is cheaper than new customer acquisition. The model identifies high-propensity customers to prioritise outreach and improve campaign ROI.

### Data Note

All data is synthetic, designed to mimic health insurance cross-sell patterns. The pipeline architecture is production-ready for real anonymised data.
