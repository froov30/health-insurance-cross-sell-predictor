# Architecture — Health Insurance Cross-Sell Predictor

## System Architecture Diagram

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

## ER Diagram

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

## Data Flow — Single Customer Prediction

```mermaid
sequenceDiagram
    participant User
    participant UI as Streamlit / API
    participant Pred as CrossSellPredictor
    participant Pipeline as XGBoost Pipeline
    participant DB as SQLite

    User->>UI: Submit customer features
    UI->>UI: Validate 18 required fields
    UI->>Pred: predict_one(record, threshold)
    Pred->>Pred: _prepare_input(record)
    Pred->>Pipeline: predict_proba(X)
    Pipeline-->>Pred: probability [0, 1]
    Pred->>Pred: Apply threshold → binary label
    Pred-->>UI: {probability, prediction, label}
    UI->>DB: save_prediction(audit record)
    DB-->>UI: OK
    UI-->>User: Display gauge chart + metrics
```

## Data Flow — Model Training Pipeline

```mermaid
sequenceDiagram
    participant Setup as run_setup.py
    participant Gen as generate_data.py
    participant FS as feature_selection.py
    participant Train as train_model.py
    participant DB as SQLite

    Setup->>Gen: save_dataset()
    Gen-->>Setup: 380K CSV saved

    Setup->>Train: train()
    Train->>FS: select_top_features(df)
    FS->>FS: t-tests (numeric) + chi-square (categorical)
    FS-->>Train: top 8 features + rankings

    Train->>Train: Preprocess → SMOTE → XGBoost
    Train->>Train: Evaluate on test set
    Train->>Train: Save model.pkl + metrics.json
    Train->>DB: save_model_metadata()
    Train->>DB: load_customers_from_csv(5K sample)
    Train-->>Setup: metrics dict
```

## Key Design Decisions

| Decision | Rationale |
|----------|-----------|
| **XGBoost over logistic regression** | Non-linear relationships, automatic feature interactions, state-of-the-art tabular performance |
| **SMOTE over class weights** | Explicit synthetic sample generation provides better minority class learning for 8% positive rate |
| **Hypothesis testing for feature selection** | Interpretability independent of black-box model; chi-square and t-test provide statistical rigour |
| **All 18 features for training** | Top 8 from hypothesis testing are for reporting only; XGBoost benefits from all available features |
| **SQLite for audit trail** | Zero-config, file-based; production would use PostgreSQL or cloud warehouse |
| **Streamlit + Flask dual interface** | Streamlit for analyst demos, Flask for CRM/system integration; same model, different consumers |
| **Synthetic data** | Portfolio project; pipeline architecture is production-ready for real anonymised data |
| **imbalanced-learn Pipeline** | Ensures SMOTE is applied only on training data (no data leakage to test set) |
| **Stratified train/test split** | Preserves 8% positive rate in both sets for reliable evaluation |
| **Threshold parameter in API** | Allows business to tune precision-recall tradeoff per campaign |
