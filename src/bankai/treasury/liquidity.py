"""Liquidity: forecast daily net deposit flows and compute the Liquidity Coverage Ratio.

Treasury funds tomorrow's outflows today. A forecast with honest uncertainty (quantiles,
not a point) tells the desk how much buffer to keep: the 5% quantile is a "bad but normal"
day; regulatory stress (LCR) covers 30 days of severe outflows.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor


def make_deposit_flows(days: int = 730, seed: int = 0) -> pd.DataFrame:
    """Daily net retail deposit flows with payday, month-end, weekday and tax-day effects."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-01", periods=days)
    dom = dates.day.to_numpy()
    flow = (
        rng.normal(0, 12, size=days)
        + 45 * ((dom >= 1) & (dom <= 2))  # salary credits early in the month
        + 30 * (dom == 15)  # mid-month payroll
        - 35 * (dates.is_month_end.astype(int))  # bills, card payments
        - 25 * ((dates.month.isin([3, 6, 9, 12])) & (dom >= 24) & (dom <= 26))  # tax payments
        - 6 * (dates.day_of_week.to_numpy() == 4)  # Friday withdrawals
    )
    return pd.DataFrame({"date": dates, "net_flow": flow})


def _features(dates: pd.DatetimeIndex) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "dom": dates.day,
            "dow": dates.day_of_week,
            "month": dates.month,
            "month_end": dates.is_month_end.astype(int),
            "quarter_month": (dates.month % 3 == 0).astype(int),
        }
    )


def forecast_deposit_flows(
    history: pd.DataFrame, horizon_dates: pd.DatetimeIndex, quantiles=(0.05, 0.5, 0.95)
) -> pd.DataFrame:
    """Quantile gradient boosting on calendar features; one model per quantile."""
    X = _features(pd.DatetimeIndex(history["date"]))
    Xf = _features(horizon_dates)
    out = {"date": horizon_dates}
    for q in quantiles:
        m = GradientBoostingRegressor(
            loss="quantile", alpha=q, n_estimators=200, max_depth=3, random_state=0
        )
        m.fit(X, history["net_flow"])
        out[f"q{int(q * 100):02d}"] = m.predict(Xf)
    return pd.DataFrame(out)


def lcr(hqla: dict[str, float], outflows: dict[str, float], inflows: float) -> float:
    """Basel III LCR = HQLA after haircuts / (30-day stressed outflows - capped inflows) >= 100%.

    ``hqla``: {"level1": x, "level2a": y, "level2b": z} market values.
    ``outflows``: {name: balance * run_off_rate}, i.e. stressed 30-day outflow per category.
    """
    l1 = hqla.get("level1", 0.0)
    l2a = 0.85 * hqla.get("level2a", 0.0)
    l2b = 0.50 * hqla.get("level2b", 0.0)
    # Level 2 capped at 40% of HQLA, level 2B at 15% (simplified cap rule).
    l2b = min(l2b, 0.15 / 0.85 * (l1 + l2a))
    l2 = min(l2a + l2b, 2 / 3 * l1)
    stock = l1 + l2
    gross_out = sum(outflows.values())
    net_out = gross_out - min(inflows, 0.75 * gross_out)
    return stock / net_out
