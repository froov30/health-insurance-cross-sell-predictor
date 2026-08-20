"""One-command bootstrap script for the Health Insurance Cross-Sell Predictor.

Steps
-----
1. Print project banner.
2. Test database connectivity.
3. Execute SQL scripts (schema → sample data).
4. Generate synthetic dataset (380K records).
5. Train XGBoost model with SMOTE.
6. Print step-by-step summary with status icons.
7. Print next steps with commands to start API, UI, and tests.
"""
# ═══════════════════════════════════════════════════════════════════════════
# Imports
# ═══════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import logging
import sys
import traceback
from pathlib import Path

# ── Path bootstrap ──────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# ═══════════════════════════════════════════════════════════════════════════
# Logging Configuration
# ═══════════════════════════════════════════════════════════════════════════
logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s",
)
logger = logging.getLogger(__name__)

# ═══════════════════════════════════════════════════════════════════════════
# Banner (ASCII for cross-platform terminal compatibility)
# ═══════════════════════════════════════════════════════════════════════════
BANNER = r"""
+--------------------------------------------------------------+
|     Health Insurance Cross-Sell Conversion Predictor         |
|     XGBoost + SMOTE | 380K Records | SQLite                  |
|     One-Command Project Setup                                |
+--------------------------------------------------------------+
"""


# ═══════════════════════════════════════════════════════════════════════════
# Setup Steps
# ═══════════════════════════════════════════════════════════════════════════
def main() -> None:
    """Run the full project setup pipeline."""
    print(BANNER)
    results: list[tuple[str, str]] = []

    # ── Step 1: Test database connectivity ──────────────────────────────
    print("Step 1/5: Testing database connectivity...")
    try:
        from src.config import DB_PATH
        from src.db_connection import get_connection

        DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        conn = get_connection()
        conn.close()
        results.append(("Database connectivity", "[OK]"))
        logger.info("SQLite connection successful: %s", DB_PATH)
    except Exception as exc:
        results.append(("Database connectivity", "[FAIL]"))
        logger.error("Database connectivity failed: %s", exc)
        traceback.print_exc()

    # ── Step 2: Execute SQL scripts ─────────────────────────────────────
    print("Step 2/5: Executing SQL scripts (schema)...")
    try:
        from src.db_connection import execute_script

        schema_path = PROJECT_ROOT / "database" / "schema.sql"
        execute_script(schema_path)
        results.append(("SQL schema", "[OK]"))
    except Exception as exc:
        results.append(("SQL schema", "[FAIL]"))
        logger.error("SQL schema execution failed: %s", exc)
        traceback.print_exc()

    # ── Step 3: Generate synthetic dataset ──────────────────────────────
    print("Step 3/5: Generating 380K synthetic customer records...")
    try:
        from src.generate_data import save_dataset

        save_dataset()
        results.append(("Dataset generation (380K)", "[OK]"))
    except Exception as exc:
        results.append(("Dataset generation (380K)", "[FAIL]"))
        logger.error("Dataset generation failed: %s", exc)
        traceback.print_exc()

    # ── Step 4: Train model ─────────────────────────────────────────────
    print("Step 4/5: Running feature selection + XGBoost training with SMOTE...")
    try:
        from src.train_model import train

        metrics = train()
        auc = metrics.get("auc_roc", 0)
        results.append((f"Model training (AUC-ROC: {auc:.2%})", "[OK]"))
    except Exception as exc:
        results.append(("Model training", "[FAIL]"))
        logger.error("Model training failed: %s", exc)
        traceback.print_exc()
        auc = 0

    # ── Step 5: Load sample data into SQLite ────────────────────────────
    print("Step 5/5: Loading sample data into SQLite...")
    try:
        sample_data_path = PROJECT_ROOT / "database" / "sample_data.sql"
        if sample_data_path.exists():
            execute_script(sample_data_path)
            results.append(("Sample data loaded", "[OK]"))
        else:
            results.append(("Sample data loaded", "[SKIP]"))
    except Exception as exc:
        results.append(("Sample data loaded", "[FAIL]"))
        logger.error("Sample data loading failed: %s", exc)

    # ═══════════════════════════════════════════════════════════════════════
    # Summary
    # ═══════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 60)
    print("  SETUP SUMMARY")
    print("=" * 60)
    for step_name, status in results:
        print(f"  {status:>6}  {step_name}")

    any_fail = any(s == "[FAIL]" for _, s in results)
    if not any_fail:
        print("\n  All steps completed successfully!")
        if auc and auc >= 0.85:
            print(f"  Target AUC (85-88%) achieved: {auc:.2%}")
    else:
        print("\n  Some steps failed. Review the output above.")

    print("=" * 60)

    # ═══════════════════════════════════════════════════════════════════════
    # Next Steps
    # ═══════════════════════════════════════════════════════════════════════
    print("\n  Next Steps:")
    print("  ---------------------------------------------")
    print("  Start the Streamlit dashboard:")
    print("    streamlit run app/streamlit_app.py")
    print()
    print("  Start the Flask REST API:")
    print("    python api/flask_api.py")
    print()
    print("  Run the test suite:")
    print("    pytest tests/ -v")
    print()


if __name__ == "__main__":
    main()
