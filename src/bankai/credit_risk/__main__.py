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

if __name__ == "__main__":
    df = make_applicants()
    cut = int(len(df) * 0.7)
    train, test = df.iloc[:cut], df.iloc[cut:]
    sc = Scorecard().fit(train[FEATURES], train["default_12m"])
    pd_hat = sc.predict_pd(test[FEATURES])
    y = test["default_12m"].to_numpy()
    print("== Credit risk scorecard (synthetic applicants) ==")
    print(f"default rate      {y.mean():.2%}")
    print(f"Gini              {gini(y, pd_hat):.3f}")
    print(f"KS                {ks_statistic(y, pd_hat):.3f}")
    print(f"mean PD vs actual {pd_hat.mean():.2%} vs {y.mean():.2%}")
    worst = test[FEATURES].iloc[pd_hat.argmax()]
    print(f"riskiest applicant score {sc.score(worst.to_frame().T)[0]:.0f}; reasons:")
    for r in sc.reason_codes(worst):
        print(f"  - {r}")
    print("\n== IFRS 9 ECL ==")
    for e in [
        Exposure(100_000, 0.45, 0.02, 0.015, 4),
        Exposure(100_000, 0.45, 0.05, 0.015, 4),
        Exposure(100_000, 0.45, 0.05, 0.015, 4, days_past_due=120),
    ]:
        print(f"stage {stage(e)}  ECL {expected_credit_loss(e):>10,.0f}")
