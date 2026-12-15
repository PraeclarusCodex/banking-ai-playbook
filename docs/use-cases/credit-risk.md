# Credit risk

**Decisions.**
- Approve or decline.
- Set the limit and price.
- Provision for expected loss (IFRS 9).
- Hold capital.

**Data.** Application data, credit bureau (KKB in Türkiye), internal behaviour (balances,
utilisation, delinquencies), and default flags after an observation window (typically 90+
days past due within 12 months).

**Method.**
- Points-based logistic scorecards on Weight-of-Evidence-binned features are still the
  standard for retail: they are monotonic, stable and explainable to the customer and the
  validator.
- Gradient boosting often ranks a little better and serves as a challenger. Explaining it
  needs SHAP-style reason codes, and those need validation themselves.

**Metrics that matter.**
- Ranking: Gini and KS.
- Calibration: predicted vs observed default rate by score band.
- Stability: PSI between development and current population.
- Business: approval rate at a fixed bad rate.

**How it fails.**
- Reject inference: you only observe defaults for the people you approved.
- Bias against protected groups, through proxies.
- Through-the-cycle vs point-in-time PD confusion when the economy turns.

**IFRS 9.**
- ECL = PD × LGD × EAD.
- Stage 1 uses a 12-month horizon; stages 2 (significant increase in credit risk) and 3
  (credit-impaired) use lifetime.
- Real implementations use PD term structures and probability-weighted macro scenarios.

**Baseline here (`bankai.credit_risk`).**
- A quantile-binned WoE scorecard with PDO points scaling and reason codes, plus Gini and KS.
- A staging-plus-ECL function with a relative-PD SICR trigger and a 30/90 days-past-due backstop.

**Regulation.** Credit scoring of individuals is high-risk under the EU AI Act. KVKK Art. 11
and GDPR Art. 22 give customers rights over automated decisions. See
[model-risk-and-regulation.md](../model-risk-and-regulation.md).
