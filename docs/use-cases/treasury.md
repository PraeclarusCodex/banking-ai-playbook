# Treasury

Treasury manages the bank's own balance sheet. That means market risk on the trading book,
interest-rate risk on the banking book (ALM), liquidity, and FX positions. AI helps most where
forecasting behaviour is the hard part: deposits, prepayments and intraday flows. Classic
risk measures stay the backbone because regulators define them.

## Market risk: VaR and Expected Shortfall

- **Decision.** Limits per desk, capital, hedge sizing.
- **Method.**
  - Historical simulation over a rolling window, or filtered HS with a volatility model.
  - Expected Shortfall at 97.5% for FRTB.
- **Validation.**
  - Daily backtest: count days the loss exceeded yesterday's VaR.
  - The Kupiec test checks whether the exception rate equals 1%.
  - The Basel traffic light covers 250 days.
- **Baseline here.** Fat-tailed returns. Gaussian VaR fails its backtest (too many
  exceptions); historical VaR passes. That is the classic lesson in one run.

## Interest-rate risk in the banking book (IRRBB)

- **Decision.** How much to hedge with swaps; deposit and loan pricing and tenor mix.
- **Measures.**
  - Repricing gap per time bucket.
  - ΔNII: earnings over 12 months.
  - ΔEVE: economic value of equity.
  - Both are measured under Basel's shock scenarios.
- **Where ML helps.**
  - Behavioural maturity of non-maturity deposits: how long "demand" deposits really stay.
  - Mortgage prepayment.
  - Both feed the cash-flow profile.
- **Baseline here.** A stylised balance sheet funded short and lending long. A +200bp shock
  lowers both NII and EVE.

## Liquidity

- **Decision.** How large a buffer to hold and how to fund tomorrow.
- **Measures.**
  - LCR: HQLA over 30-day stressed net outflows, at least 100%. In Türkiye it applies in
    total and separately for FX.
  - NSFR for structural funding.
- **Where ML helps.**
  - Forecasting daily net deposit flows with honest uncertainty: payday, month-end, tax
    days, holidays.
  - Early-warning signals of a run, such as outflow acceleration and social-media sentiment.
- **Baseline here.** Quantile gradient boosting (5/50/95%) on calendar features learns the
  payday inflow and the month-end outflow. The LCR function applies Level 2 haircuts, caps
  and the 75% inflow cap.

## What a treasury team would ask next

- Can the deposit model be backtested like VaR: does q05 hold on 95% of days?
- How stable are behavioural deposit assumptions through a rate-hiking cycle?
- Can scenario generation (macro, rates, FX) be automated and explained to ALCO?
