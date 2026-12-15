# Use-case map

Where AI pays off in a bank, grouped by who owns the P&L or the risk. For each: the decision
it supports, typical methods, the metric that matters, and the main way it goes wrong.
★ = baseline implemented in this repo.

## Risk

| Use case | Decision | Methods | Metric that matters | Main failure mode |
|---|---|---|---|---|
| ★ Card / payment fraud | Approve, step-up (3DS/OTP), decline, in milliseconds | Gradient boosting on behavioural features, graph features, sequence models | Fraud caught per alert, loss avoided, false-decline rate | Concept drift: fraudsters adapt within weeks |
| Authorised push-payment & social-engineering scams | Hold or warn before an instant transfer | Payee risk, session/behavioural biometrics, NLP on payment reference | Scam loss avoided vs friction on good payments | Victim authorises the payment, so classic fraud labels miss it |
| AML transaction monitoring | Raise an alert, file a suspicious-activity report (MASAK in Türkiye) | Rules + ML alert scoring, graph analytics for mule networks | Productive-alert rate, SAR conversion | Regulator expects explainability; ML must augment, not silently replace, rules |
| KYC / sanctions screening | Onboard, refuse, escalate | Fuzzy name matching, entity resolution, document AI | False-positive rate at fixed recall | Transliteration (Ş/S, Ğ/G) and name-order errors |
| ★ Retail credit scoring (PD) | Approve, limit, price | Logistic scorecards, gradient boosting challengers | Gini, calibration, approval rate at fixed bad rate | Bias and reject inference; high-risk under the EU AI Act |
| SME & corporate credit | Rating, covenant monitoring | Financial-statement spreading with document AI, early-warning signals | Rating accuracy, early-warning lead time | Small samples, few defaults |
| ★ IFRS 9 provisioning | Stage and expected loss | PD/LGD/EAD models, macro scenarios | Provision accuracy vs realised losses | Overlay-driven; models must be explainable to auditors |
| Collections | Who to call, when, with what offer | Uplift models, propensity-to-pay, next-best-action | Cure rate per contact | Treating customers unfairly (conduct risk) |

## Treasury and markets

| Use case | Decision | Methods | Metric that matters | Main failure mode |
|---|---|---|---|---|
| ★ Market risk (VaR/ES) | Limits, capital | Historical simulation, filtered HS, EVT | Backtest exceptions (Basel traffic light) | Gaussian tails; stale windows in a regime shift |
| ★ IRRBB / ALM | Hedge, reprice, change deposit or loan mix | Repricing gap, ΔNII, ΔEVE under Basel shocks; ML for deposit behaviour | Earnings and value at risk vs appetite | Wrong behavioural assumptions for non-maturity deposits and prepayments |
| ★ Liquidity forecasting | Size the buffer, fund the day | Quantile models on calendar + customer features | Forecast coverage (does q05 hold 95% of days?) | Calendar shocks (holidays, tax days) and stress correlation |
| FX and deposit pricing | Spread per customer and tenor | Price elasticity, competitor-rate tracking | Margin at stable volume | Feedback loops with competitors |
| Cash and ATM logistics | How much cash, where, when | Demand forecasting, routing optimisation | Cash-out events vs idle cash cost | Holidays and payday spikes |

## Customer and operations

| Use case | Decision | Methods | Metric that matters | Main failure mode |
|---|---|---|---|---|
| ★ Contact-centre routing | Self-service, bot, human, priority | Intent classification, then LLM with retrieval (RAG) | Automated-and-wrong rate, containment, handle time | A confident wrong answer on a regulated topic |
| Agent assist & call summary | Draft answers, notes, next steps | Speech-to-text + LLM summarisation, RAG over policies | After-call work saved, QA score | Hallucinated product terms; recording consent |
| Complaint analytics | Spot systemic issues early | Topic models, LLM classification | Time to detect an issue | Sampling bias in what gets written down |
| Churn & next-best-offer | Retain, cross-sell | Survival models, uplift, recommender systems | Incremental revenue (A/B), not AUC | Spam and unsuitable product pushes |
| Document AI | Read IDs, payslips, statements, trade documents | OCR + layout models + LLM extraction | Straight-through-processing rate at fixed error | Fraudulent or edited documents |
| RM / employee copilots | Answer internal questions, draft memos | LLM + RAG over policy and product docs, access control | Time saved, answer accuracy audits | Data leakage across permission boundaries |
| Regtech & reporting | Map regulation to controls, check reports | LLM classification, rule extraction | Reviewer time saved | Treating an LLM summary as legal advice |

## How to choose what to build first

Rank candidates on **value** (loss avoided, revenue, cost), **data readiness** (labels exist,
history is long enough), **decision latency** (batch is easier than real time) and
**regulatory weight** (a high-risk AI Act system needs more evidence before go-live). Fraud
alert scoring and contact-centre agent assist usually score well on all four; fully
automated credit decisions score worst on the last.
