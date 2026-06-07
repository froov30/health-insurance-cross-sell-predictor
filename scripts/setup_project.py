"""One-command project setup: generate data, train model, init database."""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.database import init_db
from src.generate_data import save_dataset
from src.train_model import train


def main() -> None:
    print("=" * 60)
    print("Health Insurance Cross-Sell Predictor — Setup")
    print("=" * 60)

    print("\n[1/3] Generating 380K synthetic customer records...")
    save_dataset()

    print("\n[2/3] Initializing SQLite database...")
    init_db()

    print("\n[3/3] Running feature selection + XGBoost training with SMOTE...")
    metrics = train()

    auc = metrics["auc_roc"]
    print("\n" + "=" * 60)
    print(f"Setup complete! AUC-ROC: {auc:.2%}")
    if auc >= 0.85:
        print("Target AUC (85-88%) achieved.")
    else:
        print("Warning: AUC below 85%. Consider re-running with different seed.")
    print("=" * 60)
    print("\nNext steps:")
    print("  streamlit run app/streamlit_app.py")
    print("  python app/flask_api.py")


if __name__ == "__main__":
    main()
