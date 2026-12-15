"""A classic points-based scorecard: quantile bins -> Weight of Evidence -> logistic regression.

Why a scorecard and not a black box: credit decisions must be explainable to the customer
(reason codes), to the validator and to the regulator. Each bin carries a fixed number of
points, so every score decomposes into "you lost 35 points for utilisation above 78%".
Gradient boosting usually ranks a little better; banks often run it as a challenger model.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score


def gini(y: np.ndarray, score: np.ndarray) -> float:
    """Gini = 2 * AUC - 1, the usual credit-risk ranking metric."""
    return float(2 * roc_auc_score(y, score) - 1)


def ks_statistic(y: np.ndarray, score: np.ndarray) -> float:
    """Max distance between the score CDFs of defaulters and non-defaulters."""
    order = np.argsort(score)
    y = np.asarray(y)[order]
    cum_bad = np.cumsum(y) / max(1, y.sum())
    cum_good = np.cumsum(1 - y) / max(1, (1 - y).sum())
    return float(np.max(np.abs(cum_bad - cum_good)))


@dataclass
class Scorecard:
    n_bins: int = 6
    pdo: float = 20.0  # points to double the odds
    base_score: float = 600.0
    base_odds: float = 50.0  # good:bad odds at the base score
    bins_: dict[str, np.ndarray] = field(default_factory=dict, init=False)
    woe_: dict[str, pd.Series] = field(default_factory=dict, init=False)
    model_: LogisticRegression | None = field(default=None, init=False)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> Scorecard:
        for col in X.columns:
            edges = np.unique(np.quantile(X[col], np.linspace(0, 1, self.n_bins + 1)))
            edges[0], edges[-1] = -np.inf, np.inf
            self.bins_[col] = edges
            b = pd.cut(X[col], edges, include_lowest=True)
            tab = pd.crosstab(b, y)
            bad = (tab.get(1, 0) + 0.5) / (tab.get(1, 0).sum() + 0.5)
            good = (tab.get(0, 0) + 0.5) / (tab.get(0, 0).sum() + 0.5)
            self.woe_[col] = np.log(good / bad)
        self.model_ = LogisticRegression(max_iter=1000).fit(self._woe(X), y)
        return self

    def _woe(self, X: pd.DataFrame) -> pd.DataFrame:
        out = {}
        for col, edges in self.bins_.items():
            b = pd.cut(X[col], edges, include_lowest=True)
            out[col] = b.map(self.woe_[col]).astype(float).fillna(0.0)
        return pd.DataFrame(out, index=X.index)

    def predict_pd(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict_proba(self._woe(X))[:, 1]

    def score(self, X: pd.DataFrame) -> np.ndarray:
        """Points: higher is safer. score = offset + factor * ln(good/bad odds)."""
        factor = self.pdo / np.log(2)
        offset = self.base_score - factor * np.log(self.base_odds)
        p = np.clip(self.predict_pd(X), 1e-9, 1 - 1e-9)
        return offset + factor * np.log((1 - p) / p)

    def reason_codes(self, row: pd.Series, top: int = 3) -> list[str]:
        """The features that pulled this applicant's score down the most."""
        w = self._woe(row.to_frame().T).iloc[0]
        contrib = w * self.model_.coef_[0]  # negative coef*woe -> raises PD
        worst = contrib.sort_values(ascending=False).head(top)
        return [f"{name} = {row[name]}" for name in worst.index]
