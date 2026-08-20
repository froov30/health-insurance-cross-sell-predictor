# Contributing Guidelines

Thank you for your interest in contributing to the **Health Insurance Cross-Sell Conversion Predictor**!

---

## 📋 Prerequisites

Before setting up the project locally, ensure you have:
- **Python**: `3.10` or higher
- **Git**: Installed and configured
- **Virtualenv** / **conda** (recommended)

---

## 🚀 Development Setup

1. **Clone the repository**:
   ```bash
   git clone https://github.com/your-username/health-insurance-cross-sell-predictor.git
   cd health-insurance-cross-sell-predictor
   ```

2. **Create and activate a virtual environment**:
   ```bash
   python -m venv venv
   # On Windows:
   venv\Scripts\activate
   # On macOS/Linux:
   source venv/bin/activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Run single-command bootstrap setup**:
   ```bash
   python run_setup.py
   ```

---

## 🧪 Running Tests

We use `pytest` for all unit and integration testing.

```bash
# Run all tests with verbose output
pytest tests/ -v
```

All tests must pass before submitting a pull request.

---

## 🎨 Code Style Rules

### Python
- Follow **PEP 8** style guidelines.
- Use explicit type hints on public methods and functions.
- Every module, class, and public function must have a module-level or method-level docstring.
- Operational output must use `logging.getLogger(__name__)` (no bare `print()`).
- Use section banners (`# ═══` or `# ───`) to separate logical sections inside files.
- Group imports logically:
  1. Standard library
  2. Third-party packages
  3. Local module imports

### SQL
- Use **UPPERCASE** for SQL keywords (`CREATE TABLE`, `SELECT`, `INSERT`, `WHERE`).
- Use **lowercase** for table and column identifiers (`customer_id`, `customers`).
- Include inline comment blocks explaining normalisation form (3NF) and foreign key design rationale.

---

## 🔀 Pull Request Process

1. **Fork** the repository and create your feature branch:
   ```bash
   git checkout -b feature/my-new-feature
   ```
2. **Commit** your changes with clear, imperative commit messages (`Add feature X`, `Fix issue Y`).
3. Ensure all automated tests pass (`pytest tests/ -v`).
4. **Push** to your fork and submit a Pull Request targeting the `main` branch.

---

## 🐛 Reporting Bugs

If you discover a bug or unexpected behaviour:
1. Search existing issues to avoid duplicates.
2. Open a new issue with a clear title and description.
3. Include environment details (OS, Python version), steps to reproduce, and relevant log outputs or stack traces.
