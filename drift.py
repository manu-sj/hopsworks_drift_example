"""Drift detection utilities for comparing production data against training baselines.

Provides PSI (Population Stability Index) and tail-specific testing.
Reference metrics are precomputed at training time and stored with the model,
so the drift pipeline doesn't need to re-read training data.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest


def compute_reference_metrics(
    reference_df: pd.DataFrame,
    continuous_features: list[str],
    categorical_features: list[str],
    bins: int = 10,
    tail_percentile: int = 95,
) -> dict:
    """Precompute reference statistics from training data for drift detection.

    Args:
        reference_df: Training DataFrame.
        continuous_features: Continuous feature column names.
        categorical_features: Categorical feature column names.
        bins: Number of histogram bins for PSI.
        tail_percentile: Percentile for tail test threshold.

    Returns:
        Dict with 'continuous' and 'categorical' keys containing precomputed metrics.
    """
    metrics: dict = {"continuous": {}, "categorical": {}}

    for feat in continuous_features:
        values = reference_df[feat].values
        bin_edges = np.quantile(values, np.linspace(0, 1, bins + 1))
        bin_edges[0] = -np.inf
        bin_edges[-1] = np.inf

        ref_counts = np.histogram(values, bins=bin_edges)[0]
        ref_proportions = ref_counts / len(values)

        threshold = float(np.percentile(values, tail_percentile))
        expected_rate = (100 - tail_percentile) / 100

        metrics["continuous"][feat] = {
            "bin_edges": bin_edges.tolist(),
            "ref_proportions": ref_proportions.tolist(),
            "tail_threshold": threshold,
            "tail_expected_rate": expected_rate,
        }

    for feat in categorical_features:
        counts = reference_df[feat].value_counts()
        proportions = (counts / len(reference_df)).to_dict()
        metrics["categorical"][feat] = proportions

    return metrics


def save_reference_metrics(metrics: dict, path: str | Path) -> None:
    """Save reference metrics to JSON."""
    with open(path, "w") as f:
        json.dump(metrics, f, indent=2)


def load_reference_metrics(path: str | Path) -> dict:
    """Load reference metrics from JSON."""
    with open(path) as f:
        return json.load(f)


def calculate_psi(
    production: np.ndarray,
    bin_edges: list[float],
    ref_proportions: list[float],
    eps: float = 1e-6,
) -> float:
    """Calculate PSI for a continuous feature using precomputed reference bins.

    Args:
        production: Production values.
        bin_edges: Bin edges computed from reference quantiles.
        ref_proportions: Reference proportions per bin.
        eps: Small constant to avoid division by zero.

    Returns:
        PSI value (float). Higher = more drift.
    """
    edges = np.array(bin_edges)
    ref_pct = np.array(ref_proportions) + eps

    prod_counts = np.histogram(production, bins=edges)[0]
    prod_pct = prod_counts / len(production) + eps

    return float(np.sum((prod_pct - ref_pct) * np.log(prod_pct / ref_pct)))


def calculate_psi_categorical(
    production: pd.Series,
    ref_category_proportions: dict[str, float],
    eps: float = 1e-6,
) -> float:
    """Calculate PSI for a categorical feature using precomputed reference proportions.

    Args:
        production: Production category values.
        ref_category_proportions: Reference proportions per category.
        eps: Small constant to avoid division by zero.

    Returns:
        PSI value (float). Higher = more drift.
    """
    prod_counts = production.value_counts()
    all_categories = set(ref_category_proportions.keys()) | set(prod_counts.index)

    psi = 0.0
    for cat in all_categories:
        ref_pct = ref_category_proportions.get(cat, 0) + eps
        prod_pct = prod_counts.get(cat, 0) / len(production) + eps
        psi += (prod_pct - ref_pct) * np.log(prod_pct / ref_pct)

    return float(psi)


def tail_test(
    production: np.ndarray,
    threshold: float,
    expected_rate: float = 0.05,
    alpha: float = 0.05,
) -> dict:
    """Test whether production data has significantly more extreme values than expected.

    Uses a one-sided binomial test against the expected exceedance rate.

    Args:
        production: Production values.
        threshold: Precomputed percentile threshold from reference data.
        expected_rate: Expected exceedance rate (e.g., 0.05 for 95th percentile).
        alpha: Significance level.

    Returns:
        Dict with threshold, expected_rate, observed_rate, p_value, significant.
    """
    n_prod = len(production)
    n_exceed = int(np.sum(production > threshold))
    observed_rate = n_exceed / n_prod

    result = binomtest(n_exceed, n_prod, expected_rate, alternative="greater")

    return {
        "threshold": threshold,
        "expected_rate": expected_rate,
        "observed_rate": round(observed_rate, 4),
        "n_exceed": n_exceed,
        "n_total": n_prod,
        "p_value": round(result.pvalue, 6),
        "significant": result.pvalue < alpha,
    }


def run_drift_analysis(
    production_df: pd.DataFrame,
    reference_metrics: dict,
    continuous_features: list[str],
    categorical_features: list[str],
) -> dict:
    """Run full drift analysis using precomputed reference metrics.

    Args:
        production_df: Production DataFrame.
        reference_metrics: Output of compute_reference_metrics().
        continuous_features: Continuous feature names.
        categorical_features: Categorical feature names.

    Returns:
        Dict with 'psi' (feature -> PSI value) and 'tail' (feature -> tail test result).
    """
    psi_results = {}
    tail_results = {}

    for feat in continuous_features:
        ref = reference_metrics["continuous"][feat]
        psi_results[feat] = calculate_psi(
            production_df[feat].values,
            ref["bin_edges"],
            ref["ref_proportions"],
        )
        tail_results[feat] = tail_test(
            production_df[feat].values,
            ref["tail_threshold"],
            ref["tail_expected_rate"],
        )

    for feat in categorical_features:
        ref_proportions = reference_metrics["categorical"][feat]
        psi_results[feat] = calculate_psi_categorical(
            production_df[feat],
            ref_proportions,
        )

    return {"psi": psi_results, "tail": tail_results}
