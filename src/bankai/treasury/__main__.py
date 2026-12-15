import pandas as pd

from bankai.treasury import (
    eve_sensitivity,
    expected_shortfall,
    forecast_deposit_flows,
    historical_var,
    lcr,
    make_deposit_flows,
    nii_sensitivity,
    parametric_var,
    repricing_gap,
    rolling_var_backtest,
)
from bankai.treasury.alm import example_balance_sheet
from bankai.treasury.var import simulate_returns

if __name__ == "__main__":
    r = simulate_returns()
    print("== Market risk (fat-tailed daily returns, 1m notional) ==")
    print(f"99% VaR historical  {historical_var(r) * 1e6:>10,.0f}")
    print(f"99% VaR gaussian    {parametric_var(r) * 1e6:>10,.0f}")
    print(f"97.5% ES            {expected_shortfall(r) * 1e6:>10,.0f}")
    for m in ("historical", "parametric"):
        b = rolling_var_backtest(r, method=m)
        print(
            f"backtest {m:<10} exceptions {b['exceptions']:>3} / expected {b['expected']:.1f}"
            f"  Kupiec p={b['kupiec_p']:.3f}"
        )

    bs = example_balance_sheet()
    print("\n== Interest-rate risk in the banking book ==")
    for bucket, gap in repricing_gap(bs):
        print(f"gap {bucket:<8} {gap:>7,.0f}")
    for s in (0.02, -0.02):
        print(
            f"{s:+.0%} parallel: dNII {nii_sensitivity(bs, s):+7.2f}   "
            f"dEVE {eve_sensitivity(bs, s):+7.2f}"
        )

    hist = make_deposit_flows()
    future = pd.bdate_range(hist["date"].iloc[-1] + pd.Timedelta(days=1), periods=10)
    f = forecast_deposit_flows(hist, future)
    print("\n== Deposit flow forecast (next 10 business days) ==")
    print(f.round({c: 1 for c in f.columns if c != "date"}).to_string(index=False))
    ratio = lcr(
        {"level1": 120, "level2a": 40, "level2b": 10},
        {"retail_stable": 500 * 0.05, "retail_less_stable": 300 * 0.10, "corporate": 200 * 0.40},
        inflows=40,
    )
    print(f"\nLCR {ratio:.0%}  (minimum 100%)")
