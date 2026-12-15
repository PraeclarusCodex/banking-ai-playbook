"""Synthetic card transactions with a rare, feature-driven fraud label."""

from __future__ import annotations

import numpy as np
import pandas as pd

MCC = ["grocery", "fuel", "restaurant", "online_retail", "electronics", "travel", "atm_cash"]
# Relative fraud risk by merchant category (log-odds offsets).
_MCC_RISK = {
    "grocery": -1.0,
    "fuel": -0.3,
    "restaurant": -0.6,
    "online_retail": 0.8,
    "electronics": 1.0,
    "travel": 0.6,
    "atm_cash": 0.4,
}

FEATURES = [
    "amount",
    "hour",
    "mcc",
    "card_present",
    "is_foreign",
    "km_from_home",
    "tx_last_24h",
    "amount_vs_avg",
]


def make_transactions(n: int = 50_000, fraud_rate: float = 0.01, seed: int = 0) -> pd.DataFrame:
    """Return ``n`` time-ordered transactions with an ``is_fraud`` label.

    The label is drawn from a logistic model of the features, with the intercept tuned so
    the overall fraud rate is close to ``fraud_rate``. Night-time, card-not-present,
    foreign, far-from-home, bursty and unusually large transactions are riskier.
    """
    rng = np.random.default_rng(seed)
    hour = rng.choice(24, size=n, p=_hour_profile())
    mcc = rng.choice(MCC, size=n, p=[0.3, 0.12, 0.18, 0.2, 0.06, 0.06, 0.08])
    amount = np.round(rng.lognormal(mean=3.6, sigma=1.0, size=n), 2)
    card_present = (rng.random(n) < np.where(mcc == "online_retail", 0.0, 0.85)).astype(int)
    is_foreign = (rng.random(n) < 0.05).astype(int)
    km_from_home = np.round(rng.exponential(8.0, size=n) + is_foreign * rng.exponential(800, n), 1)
    tx_last_24h = rng.poisson(2.0, size=n)
    amount_vs_avg = np.round(amount / rng.lognormal(3.6, 0.5, size=n), 3)

    night = ((hour <= 5) | (hour >= 23)).astype(float)
    logit = 1.8 * (
        np.vectorize(_MCC_RISK.get)(mcc)
        + 1.2 * night
        + 1.0 * (1 - card_present)
        + 1.1 * is_foreign
        + 0.6 * np.log1p(km_from_home / 50)
        + 0.35 * np.maximum(tx_last_24h - 3, 0)
        + 0.8 * np.log1p(np.maximum(amount_vs_avg - 1, 0))
    )
    intercept = _solve_intercept(logit, fraud_rate)
    p = 1 / (1 + np.exp(-(logit + intercept)))
    is_fraud = (rng.random(n) < p).astype(int)

    start = np.datetime64("2026-01-01T00:00")
    minutes = np.sort(rng.integers(0, 60 * 24 * 180, size=n))
    return pd.DataFrame(
        {
            "timestamp": start + minutes.astype("timedelta64[m]"),
            "amount": amount,
            "hour": hour,
            "mcc": pd.Categorical(mcc, categories=MCC),
            "card_present": card_present,
            "is_foreign": is_foreign,
            "km_from_home": km_from_home,
            "tx_last_24h": tx_last_24h,
            "amount_vs_avg": amount_vs_avg,
            "is_fraud": is_fraud,
        }
    )


def _hour_profile() -> np.ndarray:
    w = np.array(
        [1, 0.6, 0.4, 0.3, 0.3, 0.5, 1, 2, 3, 4, 4, 5, 6, 5, 5, 5, 5, 6, 6, 5, 4, 3, 2, 1.5]
    )
    return w / w.sum()


def _solve_intercept(logit: np.ndarray, target: float) -> float:
    lo, hi = -20.0, 5.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if (1 / (1 + np.exp(-(logit + mid)))).mean() > target:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2
