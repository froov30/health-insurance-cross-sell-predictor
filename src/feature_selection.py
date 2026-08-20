"""Hypothesis testing for feature selection: chi-square and t-test.

Ranks all features by statistical significance against the target variable
and selects the top N predictors for reporting and interpretability.
"""
# ═══════════════════════════════════════════════════════════════════════════
# Imports
# ═══════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from src.config import (
    CATEGORICAL_FEATURES,
    HYPOTHESIS_ALPHA,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
    TOP_N_FEATURES,
    TOP_FEATURES_PATH,
)

# ═══════════════════════════════════════════════════════════════════════════
# Module-Level Setup
# ═══════════════════════════════════════════════════════════════════════════
logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════
# Data Model
# ═══════════════════════════════════════════════════════════════════════════
@dataclass
class FeatureTestResult:
    """Result of a single statistical hypothesis test on a feature."""

    feature: str
    feature_type: str
    test_name: str
    statistic: float
    p_value: float
    significant: bool
    effect_size: float | None = None


# ═══════════════════════════════════════════════════════════════════════════
# Statistical Tests
# ═══════════════════════════════════════════════════════════════════════════
def _cohens_d(group0: np.ndarray, group1: np.ndarray) -> float:
    """Compute Cohen's d effect size between two groups."""
    n0, n1 = len(group0), len(group1)
    if n0 < 2 or n1 < 2:
        return 0.0
    var0, var1 = np.var(group0, ddof=1), np.var(group1, ddof=1)
    pooled = np.sqrt(((n0 - 1) * var0 + (n1 - 1) * var1) / (n0 + n1 - 2))
    if pooled == 0:
        return 0.0
    return float((np.mean(group1) - np.mean(group0)) / pooled)


def run_t_tests(df: pd.DataFrame, target_col: str = TARGET_COLUMN) -> list[FeatureTestResult]:
    """Independent t-test for numeric features between converted vs non-converted."""
    results: list[FeatureTestResult] = []
    converted = df[df[target_col] == 1]
    not_converted = df[df[target_col] == 0]

    for feature in NUMERIC_FEATURES:
        g0 = not_converted[feature].dropna().values
        g1 = converted[feature].dropna().values
        stat, p_value = stats.ttest_ind(g1, g0, equal_var=False)
        results.append(
            FeatureTestResult(
                feature=feature,
                feature_type="numeric",
                test_name="independent_t_test",
                statistic=float(stat),
                p_value=float(p_value),
                significant=bool(p_value < HYPOTHESIS_ALPHA),
                effect_size=_cohens_d(g0, g1),
            )
        )
    logger.info("Completed %d t-tests on numeric features", len(results))
    return results


def run_chi_square_tests(df: pd.DataFrame, target_col: str = TARGET_COLUMN) -> list[FeatureTestResult]:
    """Chi-square test of independence for categorical features vs target."""
    results: list[FeatureTestResult] = []
    for feature in CATEGORICAL_FEATURES:
        contingency = pd.crosstab(df[feature], df[target_col])
        stat, p_value, _, _ = stats.chi2_contingency(contingency)
        n = contingency.values.sum()
        effect = np.sqrt(stat / (n * (min(contingency.shape) - 1))) if n > 0 else 0.0
        results.append(
            FeatureTestResult(
                feature=feature,
                feature_type="categorical",
                test_name="chi_square",
                statistic=float(stat),
                p_value=float(p_value),
                significant=bool(p_value < HYPOTHESIS_ALPHA),
                effect_size=float(effect),
            )
        )
    logger.info("Completed %d chi-square tests on categorical features", len(results))
    return results


# ═══════════════════════════════════════════════════════════════════════════
# Ranking & Selection
# ═══════════════════════════════════════════════════════════════════════════
def rank_features(test_results: list[FeatureTestResult]) -> list[dict[str, Any]]:
    """Rank features by significance and effect size (lower p-value = higher rank)."""
    ranked = sorted(
        test_results,
        key=lambda r: (r.p_value, -abs(r.effect_size or 0)),
    )
    output = []
    for rank, result in enumerate(ranked, start=1):
        row = asdict(result)
        row["rank"] = rank
        output.append(row)
    return output


def select_top_features(
    df: pd.DataFrame,
    top_n: int = TOP_N_FEATURES,
    save_path=TOP_FEATURES_PATH,
) -> tuple[list[str], list[dict[str, Any]]]:
    """Run hypothesis tests and return top N predictors."""
    t_results = run_t_tests(df)
    chi_results = run_chi_square_tests(df)
    all_results = t_results + chi_results
    ranked = rank_features(all_results)
    top_features = [r["feature"] for r in ranked[:top_n]]

    save_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "alpha": HYPOTHESIS_ALPHA,
        "top_n": top_n,
        "top_features": top_features,
        "all_tests": ranked,
    }
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    logger.info("Selected top %d features: %s", top_n, top_features)
    return top_features, ranked
