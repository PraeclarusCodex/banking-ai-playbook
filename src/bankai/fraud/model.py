"""Train a fraud model on a time split and pick the alert threshold that minimises cost.

Fraud is rare, so accuracy and ROC-AUC flatter the model. What a fraud team runs on is:
- PR-AUC (average precision): ranking quality where positives are scarce.
- Recall at a fixed alert budget: analysts can only review so many cases per day.
- Expected cost: a missed fraud costs its amount; a false alert costs analyst time
  and customer friction.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

from bankai.fraud.data import FEATURES


@dataclass(frozen=True)
class FraudReport:
    test_fraud_rate: float
    pr_auc: float
    roc_auc: float
    recall_at_budget: float
    alert_budget: float
    best_threshold: float
    cost_with_model: float
    cost_no_model: float

    @property
    def cost_saving(self) -> float:
        return 1 - self.cost_with_model / self.cost_no_model


def train_and_evaluate(
    df: pd.DataFrame,
    test_share: float = 0.3,
    alert_budget: float = 0.01,
    review_cost: float = 5.0,
    seed: int = 0,
) -> FraudReport:
    """Fit on the earliest ``1 - test_share`` of the data and evaluate on the rest.

    A time split, never a random one: fraud patterns drift, and a random split leaks the
    future into training.
    """
    df = df.sort_values("timestamp")
    cut = int(len(df) * (1 - test_share))
    train, test = df.iloc[:cut], df.iloc[cut:]

    model = HistGradientBoostingClassifier(
        max_iter=300,
        learning_rate=0.05,
        categorical_features="from_dtype",
        class_weight="balanced",
        random_state=seed,
    )
    model.fit(train[FEATURES], train["is_fraud"])
    score = model.predict_proba(test[FEATURES])[:, 1]
    y = test["is_fraud"].to_numpy()
    amount = test["amount"].to_numpy()

    k = max(1, int(len(test) * alert_budget))
    top_k = np.argsort(-score)[:k]
    recall_at_budget = y[top_k].sum() / max(1, y.sum())

    threshold, cost = best_cost_threshold(score, y, amount, review_cost)
    return FraudReport(
        test_fraud_rate=float(y.mean()),
        pr_auc=float(average_precision_score(y, score)),
        roc_auc=float(roc_auc_score(y, score)),
        recall_at_budget=float(recall_at_budget),
        alert_budget=alert_budget,
        best_threshold=threshold,
        cost_with_model=cost,
        cost_no_model=float((amount * y).sum()),
    )


def expected_cost(
    score: np.ndarray, y: np.ndarray, amount: np.ndarray, threshold: float, review_cost: float
) -> float:
    """Missed fraud costs its amount; each alert costs ``review_cost``; caught fraud costs 0."""
    alert = score >= threshold
    missed = (~alert) & (y == 1)
    return float(amount[missed].sum() + review_cost * alert.sum())


def best_cost_threshold(
    score: np.ndarray, y: np.ndarray, amount: np.ndarray, review_cost: float
) -> tuple[float, float]:
    grid = np.unique(np.quantile(score, np.linspace(0.5, 0.9999, 400)))
    costs = [expected_cost(score, y, amount, t, review_cost) for t in grid]
    i = int(np.argmin(costs))
    return float(grid[i]), float(costs[i])
