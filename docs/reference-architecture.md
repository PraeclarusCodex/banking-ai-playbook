# Reference architecture

One platform, many models. The same pieces serve fraud, credit, treasury and the contact
centre. What differs is latency and who reviews the output.

```mermaid
flowchart LR
  subgraph Sources
    CB[Core banking] --> L
    CARD[Card switch / payments] --> S
    CRM[CRM, call recordings] --> L
    MKT[Market data] --> L
  end
  S[Event stream] --> FS
  L[Lakehouse: bronze, silver, gold] --> FS[Feature store: offline and online, point-in-time]
  FS --> TR[Training and experiments]
  TR --> REG[Model registry + model card]
  REG --> VAL{Independent validation}
  VAL -->|approved| SRV[Serving]
  SRV -->|ms| RT[Real-time decisions: fraud, payments]
  SRV -->|batch| BT[Batch: credit, IFRS 9, ALM, liquidity]
  SRV --> LLM[LLM gateway: RAG, PII redaction, guardrails]
  LLM --> CC[Contact centre and employee copilots]
  RT --> MON[Monitoring: drift, performance, fairness, cost]
  BT --> MON
  CC --> MON
  MON -->|breach| VAL
  RT --> HUM[Human review queues]
  CC --> HUM
```

## Design choices that matter in a bank

- **Point-in-time features.** Every training row sees only what was known at decision time.
  This is the single biggest source of models that look great offline and fail live.
- **Same features offline and online.** Fraud features computed one way in training and
  another in the card switch silently ruin the model.
- **Registry and model card before serving.** Nothing reaches production without an owner,
  intended use, limits, validation report and monitoring thresholds
  ([template](templates/model-card.md)).
- **Independent validation.** The team that builds a model does not sign it off: three lines
  of defence.
- **LLM gateway.** One controlled path to any LLM: PII redaction, prompt and response
  logging, retrieval only from approved sources, output checks, per-use-case allow-lists.
  For bank secrecy and data-residency reasons, many Turkish banks host models on-premises or
  in an in-country cloud.
- **Human review queues are part of the system.** Their capacity sets the alert budget in
  fraud and AML and the automation threshold in the contact centre.
- **Monitoring closes the loop.** Population stability (PSI), performance on matured labels,
  fairness by protected group where lawful, and unit cost. A breach sends the model back to
  validation, not just to retraining.
