-- ============================================================================
-- Health Insurance Cross-Sell Predictor — Database Schema
-- Engine: SQLite
-- ============================================================================
-- Normalisation: All tables are in 3NF.
--   - Every non-key column depends on the whole primary key (2NF).
--   - No transitive dependencies between non-key columns (3NF).
-- ============================================================================

-- ── customers ──────────────────────────────────────────────────────────────
-- Stores customer demographic, financial, and behavioural attributes.
-- Normalisation: 3NF — customer_id is the sole determinant of all columns.
--   No column is derivable from another non-key column.
--   income_bracket is a categorical feature captured independently of
--   annual_income to support business-defined segmentation rules.
CREATE TABLE IF NOT EXISTS customers (
    customer_id                 TEXT PRIMARY KEY,
    customer_age                INTEGER,
    gender                      TEXT,
    region                      TEXT,
    existing_policy_type        TEXT,
    policy_tenure_months        INTEGER,
    premium_amount              REAL,
    claim_history_count         INTEGER,
    chronic_condition_flag      TEXT,
    family_size                 INTEGER,
    income_bracket              TEXT,
    digital_engagement_score    REAL,
    hospital_visits_last_year   INTEGER,
    wellness_program_enrolled   TEXT,
    payment_mode                TEXT,
    credit_score_band           TEXT,
    previous_cross_sell_attempts INTEGER,
    customer_satisfaction_score REAL,
    annual_income               REAL,
    health_insurance_purchased  INTEGER,
    created_at                  TEXT DEFAULT CURRENT_TIMESTAMP
);

-- ── predictions ────────────────────────────────────────────────────────────
-- Audit log of every cross-sell conversion score produced by the model.
-- FK: customer_id references customers(customer_id).
--   Intentionally NOT enforced as a hard FK because predictions may be
--   generated for customers not yet loaded into the local demo DB.
-- Normalisation: 3NF — id is the sole determinant. model_version is stored
--   per prediction to allow traceability across model retraining cycles.
CREATE TABLE IF NOT EXISTS predictions (
    id                      INTEGER PRIMARY KEY AUTOINCREMENT,
    customer_id             TEXT,
    conversion_probability  REAL,
    conversion_prediction   INTEGER,
    model_version           TEXT,
    source                  TEXT,       -- 'api_single', 'api_batch', 'streamlit', 'streamlit_batch'
    created_at              TEXT DEFAULT CURRENT_TIMESTAMP
);

-- ── model_metadata ─────────────────────────────────────────────────────────
-- Records training metrics and top features for each model version.
-- Normalisation: 3NF — id is the sole determinant. top_features is stored
--   as a JSON array string for flexibility (no separate junction table
--   needed for a lightweight audit trail).
CREATE TABLE IF NOT EXISTS model_metadata (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    model_version   TEXT,
    auc_roc         REAL,
    accuracy        REAL,
    precision_score REAL,
    recall          REAL,
    f1_score        REAL,
    top_features    TEXT,       -- JSON array of feature names
    trained_at      TEXT,
    notes           TEXT
);
