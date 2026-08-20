"""Data access gateway for the Health Insurance Cross-Sell Predictor.

This is the **only** module that imports a database driver (``sqlite3``).
The rest of the codebase is engine-agnostic and interacts with the database
exclusively through the functions exposed here.

Public API
----------
- ``get_connection()``   — Return a new SQLite connection.
- ``execute_query()``    — Run a parameterised query and return rows.
- ``execute_script()``   — Run a multi-statement SQL script file.
- ``init_db()``          — Create tables from ``database/schema.sql``.
- ``load_customers_from_csv()`` — Bulk-load customer CSV into SQLite.
- ``save_prediction()``  — Insert a single prediction audit record.
- ``save_model_metadata()`` — Insert model training metadata.
- ``get_recent_predictions()`` — Fetch recent prediction log entries.
- ``get_model_metadata()`` — Fetch model training history.
"""
# ═══════════════════════════════════════════════════════════════════════════
# Imports
# ═══════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import json
import logging
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import DB_PATH

# ═══════════════════════════════════════════════════════════════════════════
# Module-Level Setup
# ═══════════════════════════════════════════════════════════════════════════
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCHEMA_PATH = PROJECT_ROOT / "database" / "schema.sql"
SAMPLE_DATA_PATH = PROJECT_ROOT / "database" / "sample_data.sql"


# ═══════════════════════════════════════════════════════════════════════════
# Core Connection API
# ═══════════════════════════════════════════════════════════════════════════
def get_connection(db_path: Path = DB_PATH) -> sqlite3.Connection:
    """Return a new SQLite connection with Row factory enabled."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    return conn


def execute_query(
    query: str,
    params: tuple = (),
    db_path: Path = DB_PATH,
) -> list[sqlite3.Row]:
    """Execute a parameterised SQL query and return all result rows."""
    with get_connection(db_path) as conn:
        cursor = conn.execute(query, params)
        return cursor.fetchall()


def execute_script(script_path: Path, db_path: Path = DB_PATH) -> None:
    """Execute a multi-statement SQL script from a file."""
    if not script_path.exists():
        logger.warning("SQL script not found: %s", script_path)
        return
    sql = script_path.read_text(encoding="utf-8")
    with get_connection(db_path) as conn:
        conn.executescript(sql)
        conn.commit()
    logger.info("Executed SQL script: %s", script_path.name)


# ═══════════════════════════════════════════════════════════════════════════
# Database Initialisation
# ═══════════════════════════════════════════════════════════════════════════
def init_db(db_path: Path = DB_PATH) -> None:
    """Create tables from ``database/schema.sql`` if they do not exist."""
    execute_script(SCHEMA_PATH, db_path)
    logger.info("Database initialised at %s", db_path)


# ═══════════════════════════════════════════════════════════════════════════
# Customer Operations
# ═══════════════════════════════════════════════════════════════════════════
def load_customers_from_csv(
    csv_path: Path,
    db_path: Path = DB_PATH,
    sample_size: int | None = 5000,
) -> int:
    """Load customer records from CSV into SQLite (optionally sample for demo DB)."""
    init_db(db_path)
    df = pd.read_csv(csv_path)
    if sample_size and len(df) > sample_size:
        df = df.sample(n=sample_size, random_state=42)

    with get_connection(db_path) as conn:
        df.to_sql("customers", conn, if_exists="replace", index=False)
    logger.info("Loaded %d customer records into SQLite", len(df))
    return len(df)


# ═══════════════════════════════════════════════════════════════════════════
# Prediction Operations
# ═══════════════════════════════════════════════════════════════════════════
def save_prediction(
    customer_id: str,
    probability: float,
    prediction: int,
    model_version: str,
    source: str = "api",
    db_path: Path = DB_PATH,
) -> None:
    """Insert a single prediction audit record."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO predictions
                (customer_id, conversion_probability, conversion_prediction,
                 model_version, source, created_at)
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


def get_recent_predictions(limit: int = 50, db_path: Path = DB_PATH) -> pd.DataFrame:
    """Fetch recent prediction log entries."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        return pd.read_sql_query(
            f"SELECT * FROM predictions ORDER BY id DESC LIMIT {int(limit)}",
            conn,
        )


# ═══════════════════════════════════════════════════════════════════════════
# Model Metadata Operations
# ═══════════════════════════════════════════════════════════════════════════
def save_model_metadata(
    metrics: dict[str, Any],
    top_features: list[str],
    db_path: Path = DB_PATH,
) -> None:
    """Insert model training metadata into the database."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO model_metadata
                (model_version, auc_roc, accuracy, precision_score, recall,
                 f1_score, top_features, trained_at, notes)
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


def get_model_metadata(db_path: Path = DB_PATH) -> pd.DataFrame:
    """Fetch model training history."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        return pd.read_sql_query(
            "SELECT * FROM model_metadata ORDER BY id DESC LIMIT 5",
            conn,
        )
