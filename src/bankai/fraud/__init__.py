"""Card fraud detection: synthetic data, a gradient-boosted model, cost-based alerting."""

from bankai.fraud.data import make_transactions
from bankai.fraud.model import FraudReport, train_and_evaluate

__all__ = ["FraudReport", "make_transactions", "train_and_evaluate"]
