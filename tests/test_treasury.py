import numpy as np
import pandas as pd
import pytest

from bankai.treasury import (
    CashFlow,
    eve_sensitivity,
    expected_shortfall,
    forecast_deposit_flows,
    historical_var,
    kupiec_pof,
    lcr,
    make_deposit_flows,
    nii_sensitivity,
    repricing_gap,
)
from bankai.treasury.alm import example_balance_sheet
from bankai.treasury.var import simulate_returns


def test_var_and_es_ordering():
    r = simulate_returns(n=5000, seed=4)
    assert historical_var(r, 0.99) > historical_var(r, 0.95) > 0
    assert expected_shortfall(r, 0.975) >= historical_var(r, 0.975)


def test_kupiec_accepts_correct_rate_and_rejects_bad():
    assert kupiec_pof(10, 1000, 0.99)[1] > 0.5
    assert kupiec_pof(30, 1000, 0.99)[1] < 0.01


def test_liability_sensitive_bank_loses_eve_when_rates_rise():
    bs = example_balance_sheet()
    assert eve_sensitivity(bs, 0.02) < 0 < eve_sensitivity(bs, -0.02)
    assert nii_sensitivity(bs, 0.02) < 0


def test_gap_sums_to_net_position():
    flows = [CashFlow(100, 0.5, 0.05), CashFlow(-80, 0.1, 0.02), CashFlow(50, 6, 0.04)]
    assert sum(g for _, g in repricing_gap(flows)) == pytest.approx(70)


def test_deposit_forecast_quantiles_are_ordered():
    hist = make_deposit_flows(days=400, seed=5)
    future = pd.bdate_range(hist["date"].iloc[-1] + pd.Timedelta(days=1), periods=40)
    f = forecast_deposit_flows(hist, future)
    assert (f["q05"] <= f["q50"] + 1e-9).mean() > 0.9
    assert (f["q50"] <= f["q95"] + 1e-9).mean() > 0.9
    # the model learned the month-end outflow
    me = f["q50"][future.is_month_end]
    if len(me):
        assert me.mean() < f["q50"][~future.is_month_end].median()


def test_lcr_haircuts_and_caps():
    assert lcr({"level1": 100}, {"x": 100}, inflows=0) == pytest.approx(1.0)
    # inflows capped at 75% of outflows
    assert lcr({"level1": 100}, {"x": 100}, inflows=1000) == pytest.approx(4.0)
    # level 2 cannot exceed 2/3 of level 1 (40% of total)
    assert lcr({"level1": 60, "level2a": 1000}, {"x": 100}, inflows=0) == pytest.approx(1.0)
    assert np.isfinite(lcr({"level1": 1, "level2b": 50}, {"x": 10}, inflows=0))
