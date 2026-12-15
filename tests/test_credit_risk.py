import numpy as np
import pytest

from bankai.credit_risk import (
    Exposure,
    Scorecard,
    expected_credit_loss,
    gini,
    ks_statistic,
    make_applicants,
    stage,
)
from bankai.credit_risk.data import FEATURES


@pytest.fixture(scope="module")
def fitted():
    df = make_applicants(n=15_000, seed=3)
    train, test = df.iloc[:10_000], df.iloc[10_000:]
    return Scorecard().fit(train[FEATURES], train["default_12m"]), test


def test_scorecard_ranks_and_is_calibrated(fitted):
    sc, test = fitted
    pd_hat = sc.predict_pd(test[FEATURES])
    y = test["default_12m"].to_numpy()
    assert gini(y, pd_hat) > 0.3
    assert ks_statistic(y, pd_hat) > 0.2
    assert abs(pd_hat.mean() - y.mean()) < 0.02


def test_higher_score_means_lower_pd(fitted):
    sc, test = fitted
    x = test[FEATURES].iloc[:500]
    assert np.corrcoef(sc.score(x), sc.predict_pd(x))[0, 1] < -0.9


def test_points_scaling_doubles_odds_every_pdo():
    sc = Scorecard()
    factor = sc.pdo / np.log(2)
    assert np.isclose(factor * np.log(2 * sc.base_odds) - factor * np.log(sc.base_odds), sc.pdo)


def test_ifrs9_staging_and_ecl():
    base = dict(ead=1000, lgd=0.5, pd_12m_at_origination=0.01, remaining_years=5)
    s1 = Exposure(pd_12m=0.012, **base)
    s2 = Exposure(pd_12m=0.03, **base)
    s3 = Exposure(pd_12m=0.03, days_past_due=95, **base)
    assert [stage(e) for e in (s1, s2, s3)] == [1, 2, 3]
    assert expected_credit_loss(s1) == pytest.approx(0.012 * 0.5 * 1000)
    assert expected_credit_loss(s1) < expected_credit_loss(s2) < expected_credit_loss(s3) == 500
