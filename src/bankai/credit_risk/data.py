"""Synthetic retail loan applicants with a 12-month default flag."""

from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES = [
    "age",
    "monthly_income",
    "debt_to_income",
    "months_employed",
    "late_payments_12m",
    "card_utilisation",
]


def make_applicants(n: int = 20_000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    age = rng.integers(21, 70, size=n)
    monthly_income = np.round(rng.lognormal(10.2, 0.55, size=n), -1)
    debt_to_income = np.clip(rng.beta(2, 5, size=n) * 1.2, 0, 1.2)
    months_employed = rng.gamma(2.0, 30, size=n).astype(int)
    late_payments_12m = rng.poisson(0.4, size=n)
    card_utilisation = np.clip(rng.beta(2, 3, size=n), 0, 1)

    logit = (
        -3.2
        + 2.4 * debt_to_income
        + 0.65 * late_payments_12m
        + 1.6 * card_utilisation
        - 0.012 * np.minimum(months_employed, 120)
        - 0.35 * (np.log(monthly_income) - 10.2)
        - 0.015 * (age - 21)
    )
    default = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return pd.DataFrame(
        {
            "age": age,
            "monthly_income": monthly_income,
            "debt_to_income": debt_to_income.round(3),
            "months_employed": months_employed,
            "late_payments_12m": late_payments_12m,
            "card_utilisation": card_utilisation.round(3),
            "default_12m": default,
        }
    )
