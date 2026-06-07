"""SQLite database for customers, predictions, and model metadata."""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import DB_PATH


def get_connection(db_path: Path = DB_PATH) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path = DB_PATH) -> None:
    """Create tables if they do not exist."""
    with get_connection(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS customers (
                customer_id TEXT PRIMARY KEY,
                customer_age INTEGER,
                gender TEXT,
                region TEXT,
                existing_policy_type TEXT,
                policy_tenure_months INTEGER,
                premium_amount REAL,
                claim_history_count INTEGER,
                chronic_condition_flag TEXT,
                family_size INTEGER,
                income_bracket TEXT,
                digital_engagement_score REAL,
                hospital_visits_last_year INTEGER,
                wellness_program_enrolled TEXT,
                payment_mode TEXT,
                credit_score_band TEXT,
                previous_cross_sell_attempts INTEGER,
                customer_satisfaction_score REAL,
                annual_income REAL,
                health_insurance_purchased INTEGER,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                customer_id TEXT,
                conversion_probability REAL,
                conversion_prediction INTEGER,
                model_version TEXT,
                source TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS model_metadata (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                model_version TEXT,
                auc_roc REAL,
                accuracy REAL,
                precision_score REAL,
                recall REAL,
                f1_score REAL,
                top_features TEXT,
                trained_at TEXT,
                notes TEXT
            );
            """
        )
        conn.commit()


def load_customers_from_csv(csv_path: Path, db_path: Path = DB_PATH, sample_size: int | None = 5000) -> int:
    """Load customer records from CSV into SQLite (optionally sample for demo DB)."""
    init_db(db_path)
    df = pd.read_csv(csv_path)
    if sample_size and len(df) > sample_size:
        df = df.sample(n=sample_size, random_state=42)

    with get_connection(db_path) as conn:
        df.to_sql("customers", conn, if_exists="replace", index=False)
    return len(df)


def save_prediction(
    customer_id: str,
    probability: float,
    prediction: int,
    model_version: str,
    source: str = "api",
    db_path: Path = DB_PATH,
) -> None:
    init_db(db_path)
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO predictions (customer_id, conversion_probability, conversion_prediction, model_version, source, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                customer_id,
                probability,
                prediction,
                model_version,
                source,
                datetime.now(timezone.utc).isoformat(),
            ),
        )
        conn.commit()


def save_model_metadata(metrics: dict[str, Any], top_features: list[str], db_path: Path = DB_PATH) -> None:
    init_db(db_path)
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO model_metadata (model_version, auc_roc, accuracy, precision_score, recall, f1_score, top_features, trained_at, notes)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                metrics.get("model_version", "v1.0"),
                metrics.get("auc_roc"),
                metrics.get("accuracy"),
                metrics.get("precision"),
                metrics.get("recall"),
                metrics.get("f1_score"),
                json.dumps(top_features),
                metrics.get("trained_at", datetime.now(timezone.utc).isoformat()),
                metrics.get("notes", "XGBoost + SMOTE cross-sell model"),
            ),
        )
        conn.commit()


def get_recent_predictions(limit: int = 50, db_path: Path = DB_PATH) -> pd.DataFrame:
    init_db(db_path)
    with get_connection(db_path) as conn:
        return pd.read_sql_query(
            f"SELECT * FROM predictions ORDER BY id DESC LIMIT {int(limit)}",
            conn,
        )


def get_model_metadata(db_path: Path = DB_PATH) -> pd.DataFrame:
    init_db(db_path)
    with get_connection(db_path) as conn:
        return pd.read_sql_query(
            "SELECT * FROM model_metadata ORDER BY id DESC LIMIT 5",
            conn,
        )
