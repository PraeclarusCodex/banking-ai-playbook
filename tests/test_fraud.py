import numpy as np

from bankai.fraud import make_transactions, train_and_evaluate
from bankai.fraud.model import best_cost_threshold, expected_cost


def test_fraud_rate_close_to_target():
    df = make_transactions(n=20_000, fraud_rate=0.02, seed=1)
    assert 0.012 < df["is_fraud"].mean() < 0.03
    assert df["timestamp"].is_monotonic_increasing


def test_model_beats_random_by_wide_margin():
    df = make_transactions(n=30_000, seed=2)
    r = train_and_evaluate(df)
    assert r.pr_auc > 5 * r.test_fraud_rate
    assert r.roc_auc > 0.85
    assert r.cost_with_model < r.cost_no_model


def test_expected_cost_counts_misses_and_alerts():
    score = np.array([0.9, 0.1, 0.8, 0.2])
    y = np.array([1, 1, 0, 0])
    amount = np.array([100.0, 50.0, 10.0, 10.0])
    # threshold 0.5 -> alerts on 0 and 2; misses fraud #1 (50); 2 alerts * 5
    assert expected_cost(score, y, amount, 0.5, review_cost=5) == 60.0
    t, c = best_cost_threshold(score, y, amount, review_cost=5)
    assert c <= 60.0
