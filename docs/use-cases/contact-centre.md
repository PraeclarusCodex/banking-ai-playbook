# Contact centre

**Decisions.**
- Who handles each message or call: self-service, a bot, or a human.
- At what priority.
- With what suggested answer.

**Data.** Chat and email text, call transcripts (speech-to-text), customer context
(products, recent transactions), outcomes (resolved, escalated, complaint).

**Method, in layers.**
1. **Intent classification.** A cheap, fast model (here: character n-gram TF-IDF + logistic
   regression, robust to Turkish suffixes and missing diacritics) routes the easy cases.
2. **Policy rules.** Some cases always go to a human, whatever the model says:
   - fraud signals and lost cards go urgent;
   - disputes and complaints follow regulated processes.
3. **LLM with retrieval (RAG).** For the cases that need an answer, the LLM draws only on
   approved product and policy documents, with PII redaction and logging.
4. **Agent assist.** For the human, it provides a live summary, suggested replies and
   after-call notes.

**Metrics that matter.**
- **Automated-and-wrong rate**: the conduct risk.
- Containment (share resolved without a human).
- Average handle time.
- First-contact resolution.
- Complaint rate.

Accuracy alone hides the trade-off.

**Baseline here (`bankai.call_center`).**
- Synthetic Turkish/English messages.
- The test set uses **phrasings never seen in training**, and accuracy there is about 61%.
  A random split would show ~100% and teach nothing.
- The router automates only confident predictions. At threshold 0.40 it automates about 15%
  of unseen-phrasing traffic with 1.4% automated-and-wrong. Lowering the threshold buys
  automation with risk.
- That curve is the conversation to have with the business.

**Next steps for a real bank.**
- Train on real, consented transcripts.
- Replace TF-IDF with multilingual sentence embeddings.
- Put an LLM behind the router for answer generation.
- Tune the threshold on a validation set against a target automated-and-wrong rate.
- Monitor by intent.
