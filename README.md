# Banking AI Playbook

Where AI and quantitative models earn their keep in a bank, and what it takes to run them
safely. Each area has a short write-up (problem, data, method, metrics that matter, how it
fails, regulation) and, for the four core areas, **runnable baselines on synthetic data**.

| Area | Write-up | Code | What the baseline shows |
|---|---|---|---|
| Fraud detection | [docs/use-cases/fraud-detection.md](docs/use-cases/fraud-detection.md) | `bankai.fraud` | Time-split gradient boosting, PR-AUC, recall at an alert budget, cost-optimal threshold |
| Credit risk | [docs/use-cases/credit-risk.md](docs/use-cases/credit-risk.md) | `bankai.credit_risk` | WoE scorecard with points and reason codes, Gini/KS, IFRS 9 staging and ECL |
| Treasury | [docs/use-cases/treasury.md](docs/use-cases/treasury.md) | `bankai.treasury` | VaR/ES with Kupiec backtest, IRRBB gap / ΔNII / ΔEVE, deposit-flow quantile forecast, LCR |
| Contact centre | [docs/use-cases/contact-centre.md](docs/use-cases/contact-centre.md) | `bankai.call_center` | TR/EN intent model, routing that hands risky or unclear cases to a human, the "automated and wrong" rate |

Beyond the four: **[the use-case map](docs/use-case-map.md)** (AML, KYC document AI,
collections, churn and next-best-offer, RM copilots, regtech and more),
**[a reference architecture](docs/reference-architecture.md)**,
**[model risk and regulation](docs/model-risk-and-regulation.md)** (BDDK, KVKK, EU AI Act,
Basel, IFRS 9, SR 11-7) and a **[model card template](docs/templates/model-card.md)**.

## Run it

```bash
uv sync
uv run python -m bankai.fraud
uv run python -m bankai.credit_risk
uv run python -m bankai.treasury
uv run python -m bankai.call_center
uv run pytest
```

## What the demos print (seed 0)

| Demo | Headline |
|---|---|
| Fraud | 1.0% fraud rate · PR-AUC 0.34 · ROC-AUC 0.94 · 44% of fraud caught in the top 1% of alerts · 60% less loss + review cost than no model |
| Credit | Gini 0.41 · KS 0.30 · mean PD 9.9% vs 10.5% observed · reason codes per applicant |
| Treasury | Gaussian VaR fails its backtest on fat tails (Kupiec p = 0.02), historical VaR passes (p = 0.30) · a liability-sensitive book loses EVE and NII at +200bp · LCR 167% |
| Contact centre | 61% accuracy on phrasings never seen in training — so the router automates only confident cases: 15% automated with 1.4% automated-and-wrong at threshold 0.40 |

The contact-centre number is low on purpose: a random split of template text scores ~100%
and means nothing. Testing on held-out phrasings shows why banks put embeddings or an LLM
behind a keyword model, and why the routing policy, not the classifier, carries the risk.

## Principles

1. **Measure what the business pays for.** Cost per alert, loss avoided, unsafe automation
   rate, capital and liquidity, not accuracy.
2. **Split by time.** Fraud, credit and markets drift; random splits leak the future.
3. **Explain or don't deploy.** Credit decisions need reason codes; every model needs a
   model card and an independent validation.
4. **Humans own the irreversible.** Card blocks, complaints, disputes and credit denials have
   a person in the loop or a documented appeal path.
5. **Synthetic here, real data under control there.** No customer data in this repo. Real
   deployments run under KVKK/GDPR, bank secrecy and PCI DSS.

## Layout

```
src/bankai/
  fraud/         data.py  model.py
  credit_risk/   data.py  scorecard.py  ecl.py
  treasury/      var.py   alm.py  liquidity.py
  call_center/   intents.py  router.py
docs/
  use-case-map.md  reference-architecture.md  model-risk-and-regulation.md
  use-cases/  templates/
tests/
```

---

## Türkçe özet

Bu repo, bankacılıkta yapay zekânın ve sayısal modellerin gerçekten değer ürettiği alanları
ve bunları güvenle işletmek için gerekenleri derler.

Dört ana alanda **sentetik veriyle çalışan modeller** var:

- **Dolandırıcılık tespiti:** zaman bazlı test, alarm bütçesi ve maliyete göre eşik seçimi.
- **Kredi riski:** puan kartı, ret gerekçeleri ve IFRS 9 beklenen kredi zararı.
- **Hazine:**
  - piyasa riski: VaR/ES ve geriye dönük test;
  - bankacılık hesaplarından kaynaklanan faiz riski: vade uyumsuzluğu, net faiz geliri (NII) ve özkaynağın ekonomik değeri (EVE) duyarlılığı;
  - likidite: mevduat akışı tahmini ve LCR.
- **Çağrı merkezi:** Türkçe/İngilizce niyet sınıflandırma ve riskli ya da belirsiz
  durumları müşteri temsilcisine aktaran yönlendirme.

Diğer alanlar [kullanım alanı haritasında](docs/use-case-map.md) özetlenir: AML, KYC, tahsilat,
müşteri kaybı, kişiye özel ürün önerisi ve portföy yöneticisi asistanları.
[Regülasyon notu](docs/model-risk-and-regulation.md) BDDK, KVKK ve AB Yapay Zekâ Yasası'nın
modellere etkisini anlatır.

Tüm veriler sentetiktir. Hiçbir sonuç, bankanın kendi verisiyle doğrulanmadan gerçek bir
karar için kullanılmamalıdır.

## License

MIT. All data is synthetic; nothing here is advice or a validated model.
