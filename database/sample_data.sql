-- ============================================================================
-- Health Insurance Cross-Sell Predictor — Sample Data
-- Engine: SQLite
-- ============================================================================
-- Insertion order follows FK dependency: customers → predictions → model_metadata.
-- Run AFTER schema.sql has been executed.
-- ============================================================================

-- ── customers (parent table) ───────────────────────────────────────────────
-- 5 representative demo customers covering diverse profiles.
INSERT OR IGNORE INTO customers (
    customer_id, customer_age, gender, region, existing_policy_type,
    policy_tenure_months, premium_amount, claim_history_count,
    chronic_condition_flag, family_size, income_bracket,
    digital_engagement_score, hospital_visits_last_year,
    wellness_program_enrolled, payment_mode, credit_score_band,
    previous_cross_sell_attempts, customer_satisfaction_score,
    annual_income, health_insurance_purchased
) VALUES
    ('CUST0000001', 42, 'Female', 'South', 'Life',
     48, 18500.00, 0, 'Yes', 4, 'High',
     72.50, 3, 'Yes', 'Auto-debit', 'Good',
     1, 4.2, 1200000.00, 1),

    ('CUST0000002', 35, 'Male', 'North', 'Motor',
     24, 8200.00, 2, 'No', 2, 'Medium',
     45.30, 0, 'No', 'Credit Card', 'Fair',
     3, 3.5, 650000.00, 0),

    ('CUST0000003', 58, 'Female', 'West', 'Home',
     120, 32000.00, 1, 'Yes', 5, 'Premium',
     28.90, 5, 'Yes', 'Auto-debit', 'Excellent',
     0, 4.8, 3200000.00, 1),

    ('CUST0000004', 27, 'Male', 'East', 'Travel',
     6, 4500.00, 0, 'No', 1, 'Low',
     85.60, 1, 'No', 'UPI', 'Good',
     2, 3.9, 420000.00, 0),

    ('CUST0000005', 45, 'Female', 'Central', 'Personal Loan',
     36, 15000.00, 3, 'Yes', 3, 'High',
     62.10, 4, 'Yes', 'Credit Card', 'Good',
     1, 4.0, 1450000.00, 1);

-- ── predictions (child of customers) ───────────────────────────────────────
-- Sample prediction log entries demonstrating different sources.
INSERT OR IGNORE INTO predictions (
    customer_id, conversion_probability, conversion_prediction,
    model_version, source, created_at
) VALUES
    ('CUST0000001', 0.8791, 1, 'v1.0', 'api_single', '2026-01-15T10:30:00Z'),
    ('CUST0000002', 0.1234, 0, 'v1.0', 'streamlit',  '2026-01-15T10:31:00Z'),
    ('CUST0000003', 0.9102, 1, 'v1.0', 'api_batch',  '2026-01-15T10:32:00Z');

-- ── model_metadata (independent table) ─────────────────────────────────────
-- Initial training run metadata.
INSERT OR IGNORE INTO model_metadata (
    model_version, auc_roc, accuracy, precision_score, recall,
    f1_score, top_features, trained_at, notes
) VALUES
    ('v1.0', 0.8833, 0.9254, 0.5642, 0.2947, 0.3872,
     '["policy_tenure_months","annual_income","chronic_condition_flag","premium_amount","hospital_visits_last_year","wellness_program_enrolled","income_bracket","existing_policy_type"]',
     '2026-01-15T10:00:00Z',
     'XGBoost + SMOTE cross-sell model');
