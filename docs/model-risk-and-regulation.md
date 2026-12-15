# Model risk and regulation

Not legal advice. A map of what usually applies, to be checked against the current text and
the bank's own compliance function.

## Türkiye

- **Banking Law No. 5411 and BDDK regulations.** The information-systems and e-banking
  regulation (2020) covers risk management, outsourcing, logging and data localisation for
  banking systems. That includes models and any cloud or LLM provider. Bank secrecy limits
  what customer data can leave the bank.
- **KVKK (Law No. 6698).** A lawful basis is needed for every processing purpose, and
  cross-border transfer is restricted. Art. 11 gives the data subject the right to object
  to a result against them that arises exclusively from automated analysis.
- **MASAK** (financial-intelligence unit): AML/CFT obligations and suspicious-transaction
  reporting. ML can prioritise alerts, but the bank remains accountable for every decision
  not to report.
- **BDDK liquidity coverage regulation.** The LCR applies in total and separately for
  foreign currency, with different minimums. See `bankai.treasury.lcr` for the mechanics.

## European Union (relevant for EU subsidiaries and EU customers)

- **EU AI Act.** AI systems that evaluate the creditworthiness of natural persons or
  establish their credit score are **high-risk** (Annex III). Fraud detection is
  explicitly carved out of that category. High-risk obligations include risk management,
  data governance, technical documentation, logging, human oversight, accuracy and
  robustness. The timetable for these obligations has been under revision, so check the
  current application date.
- **GDPR Art. 22**: limits on solely automated decisions with legal or similarly significant
  effects, such as a credit refusal, with a right to human intervention and an explanation.
- **EBA Guidelines on loan origination and monitoring**: explainability and governance of
  automated credit models.

## International standards banks are measured against

- **Basel.**
  - IRRBB (BCBS 368): ΔEVE and ΔNII under six prescribed shock scenarios.
  - LCR (BCBS 238).
  - Market risk / FRTB: ES at 97.5%.
  - VaR backtesting traffic light: 250 days at 99%, with green at 0–4 exceptions, yellow at 5–9 and red at 10+.
- **IFRS 9**: three-stage expected credit loss with forward-looking scenarios.
- **SR 11-7 (US Fed/OCC)**: the de facto global reference for model risk management. It
  covers conceptual soundness, ongoing monitoring, outcomes analysis and effective challenge
  by independent validators.
- **PCI DSS**: any model touching card data runs inside the cardholder-data environment
  controls.

## What this means for every model in this repo

| Requirement | How it shows up |
|---|---|
| Documented purpose and limits | Model card per model |
| Conceptual soundness | Write-up per use case explains why the method fits |
| Outcomes analysis | Time-split evaluation; VaR backtest; calibration of PD |
| Explainability | Scorecard reason codes; routing reasons in the contact centre |
| Human oversight | Alert budgets, urgent-to-human routing, low-confidence fallback |
| Monitoring | PSI, matured-label performance, unsafe automation rate |
