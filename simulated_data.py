"""Synthetic data generation for the fraud detection drift demo.

Generates baseline data (stable distributions) and drifted data
(with intentional drift) for demonstrating feature drift detection.
"""

import time
import uuid

import numpy as np
import pandas as pd


def generate_baseline_data(n: int = 10_000, seed: int = 42) -> pd.DataFrame:
    """Generate synthetic baseline transactions with stable distributions.

    Args:
        n: Number of transactions to generate.
        seed: Random seed for reproducibility.

    Returns:
        DataFrame with columns: transaction_id, event_time, user_id,
        amount, currency, category, fraud_label.
    """
    rng = np.random.default_rng(seed)

    base_ts = int(time.time()) - 60 * 86400  # 60 days ago
    event_times = pd.to_datetime(
        base_ts + rng.integers(0, 30 * 86400, size=n), unit="s", utc=True
    )

    df = pd.DataFrame({
        "transaction_id": [f"txn_{uuid.uuid4().hex[:12]}" for _ in range(n)],
        "event_time": event_times,
        "user_id": rng.choice(
            [f"user_{str(i).zfill(3)}" for i in range(1, 51)], size=n
        ),
        "amount": rng.normal(255, 120, size=n).clip(10, 500).round(2),
        "currency": rng.choice(
            ["USD", "EUR", "GBP"], size=n, p=[0.50, 0.30, 0.20]
        ),
        "category": rng.choice(
            ["electronics", "food", "clothing", "travel"],
            size=n,
            p=[0.25, 0.30, 0.25, 0.20],
        ),
    })

    fraud_prob = (
        0.01
        + 0.04 * (df["amount"] > 400).astype(float)
        + 0.03 * (df["category"] == "travel").astype(float)
    )
    df["fraud_label"] = rng.binomial(1, fraud_prob.clip(0, 1))

    return df


def generate_drift_data(n: int = 5_000, seed: int = 99) -> pd.DataFrame:
    """Generate synthetic drifted transactions with intentional drift.

    Drift injected:
      - amount: Normal(400, 150) vs training Normal(255, 120)
      - currency: New JPY at 30%
      - category: travel dominant at 60%

    Args:
        n: Number of transactions to generate.
        seed: Random seed for reproducibility.

    Returns:
        DataFrame with columns: transaction_id, event_time, user_id,
        amount, currency, category, fraud_label.
    """
    rng = np.random.default_rng(seed)

    base_ts = int(time.time()) - 7 * 86400  # 7 days ago
    event_times = pd.to_datetime(
        base_ts + rng.integers(0, 7 * 86400, size=n), unit="s", utc=True
    )

    df = pd.DataFrame({
        "transaction_id": [f"txn_{uuid.uuid4().hex[:12]}" for _ in range(n)],
        "event_time": event_times,
        "user_id": rng.choice(
            [f"user_{str(i).zfill(3)}" for i in range(1, 51)], size=n
        ),
        "amount": rng.normal(400, 150, size=n).clip(10, 800).round(2),
        "currency": rng.choice(
            ["USD", "EUR", "GBP", "JPY"],
            size=n,
            p=[0.30, 0.25, 0.15, 0.30],
        ),
        "category": rng.choice(
            ["electronics", "food", "clothing", "travel"],
            size=n,
            p=[0.15, 0.10, 0.15, 0.60],
        ),
    })

    fraud_prob = (
        0.01
        + 0.04 * (df["amount"] > 400).astype(float)
        + 0.03 * (df["category"] == "travel").astype(float)
    )
    df["fraud_label"] = rng.binomial(1, fraud_prob.clip(0, 0.03))

    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add engineered features to a transaction DataFrame.

    Derived features:
      - amount_log: log1p(amount) — reduces skewness
      - is_high_value: 1 if amount > 300
      - hour_of_day: hour from event_time
      - day_of_week: weekday from event_time (0=Monday)

    Args:
        df: Transaction DataFrame with 'amount' and 'event_time' columns.

    Returns:
        Copy of df with additional engineered feature columns.
    """
    df = df.copy()
    df["amount_log"] = np.log1p(df["amount"])
    df["is_high_value"] = (df["amount"] > 300).astype(int)
    df["hour_of_day"] = df["event_time"].dt.hour
    df["day_of_week"] = df["event_time"].dt.dayofweek
    return df
