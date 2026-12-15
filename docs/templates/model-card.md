# Model card: <model name> v<version>

| Field | Value |
|---|---|
| Owner (first line) | |
| Validator (second line) | |
| Use case and decision supported | |
| Risk tier | e.g. high (credit decision), medium, low |
| Regulatory classification | e.g. EU AI Act high-risk: yes/no; KVKK automated decision: yes/no |
| Status | development / validated / production / retired |

## Intended use
What decision, for which population, by whom. **Out of scope:** uses this model must not serve.

## Data
Sources, period, sample sizes, label definition and observation window, known gaps,
personal data used and its lawful basis.

## Method
Algorithm, features (with point-in-time guarantees), why this method fits (conceptual soundness).

## Performance
On an out-of-time sample: business metric, ranking, calibration, by key segment.
Comparison with the current champion.

## Explainability and fairness
How individual outputs are explained (reason codes). Fairness checks performed, and results.

## Human oversight
Where a human reviews or can override; appeal path for customers.

## Limitations and known failure modes

## Monitoring
| Metric | Threshold | Frequency | Action on breach |
|---|---|---|---|
| PSI on score | > 0.25 | monthly | revalidate |
| Performance on matured labels | | | |

## Approvals and change log
