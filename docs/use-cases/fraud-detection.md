# Fraud detection

**Decision.** For each card or payment transaction, in tens of milliseconds: approve, ask for
step-up authentication, or decline. Behind it, an analyst queue reviews flagged cases.

**Data.** Transaction (amount, merchant category, channel, card present), customer
behaviour (usual amounts, locations, hours, devices), velocity (transactions in the last
minutes or hours), and labels from chargebacks and confirmed cases. Labels arrive weeks
late, so recent data is under-labelled.

**Method.**
- Gradient-boosted trees on engineered behavioural features are the workhorse.
- Graph features (shared devices, mule accounts) and sequence models add lift at scale.
- Rules stay in place for known patterns and as a safety net.

**Metrics that matter.**
- PR-AUC, not accuracy: with 1% fraud, "never fraud" is 99% accurate.
- Recall at the alert budget: analysts can review only so many cases.
- Money: fraud loss avoided minus review cost and the revenue lost to false declines.
- Customer friction: the false-decline rate.

**How it fails.**
- Drift: fraudsters adapt, so models are retrained often and monitored daily.
- Leakage: random splits and features computed after the fact flatter offline results.
- Feedback loops: you only see labels for what you let through.

**Baseline here (`bankai.fraud`).**
- Synthetic transactions with ~1% fraud.
- The split is by time.
- `HistGradientBoostingClassifier` with class weights.
- The report covers PR-AUC, recall at a 1% alert budget, and the threshold that minimises
  missed fraud plus review cost.

**Next steps for a real bank.**
- Calibrate scores and set separate thresholds per channel.
- Add device and graph features.
- Champion/challenger in shadow mode.
- Measure in money every week.
