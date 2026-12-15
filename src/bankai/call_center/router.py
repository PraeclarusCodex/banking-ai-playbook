"""Routing policy: self-service, bot, or human, and with what priority.

The rules encode what a bank cannot get wrong:
- Anything that smells of fraud or a lost card goes to a human (or an instant card block)
  at the top of the queue, whatever the model says.
- Complaints and disputes are regulated processes with deadlines; they go to trained staff.
- When the model is unsure, it does not guess: low confidence means a human.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from sklearn.pipeline import Pipeline

SELF_SERVICE = {"balance_inquiry", "password_reset", "fx_and_transfer"}
HUMAN_REQUIRED = {"transaction_dispute", "complaint"}
URGENT = {"card_lost_stolen"}
_FRAUD_WORDS = re.compile(
    r"dolandır|çalın|calin|kimlik avı|phishing|fraud|stolen|scam|hacklendi|hacked", re.I
)


@dataclass(frozen=True)
class Route:
    intent: str
    confidence: float
    channel: str  # "self_service" | "bot" | "human"
    priority: str  # "urgent" | "high" | "normal"
    reason: str


def route(model: Pipeline, text: str, min_confidence: float = 0.4) -> Route:
    probs = model.predict_proba([text])[0]
    i = int(probs.argmax())
    intent, conf = str(model.classes_[i]), float(probs[i])

    if _FRAUD_WORDS.search(text) or intent in URGENT:
        return Route(intent, conf, "human", "urgent", "fraud or lost-card signal")
    if conf < min_confidence:
        return Route(intent, conf, "human", "normal", f"low confidence {conf:.2f}")
    if intent in HUMAN_REQUIRED:
        return Route(intent, conf, "human", "high", "regulated process")
    if intent in SELF_SERVICE:
        return Route(intent, conf, "self_service", "normal", "covered by app / IVR flow")
    return Route(intent, conf, "bot", "normal", "bot with human fallback")


def unsafe_rate(
    model: Pipeline, texts: list[str], labels: list[str], min_confidence: float = 0.4
) -> float:
    """Share of messages the system handled automatically *and* with the wrong intent.

    This, not raw accuracy, is the number that matters to the bank: a wrong answer sent by a
    machine is a conduct risk; a message handed to a human is only a cost.
    """
    bad = 0
    for text, label in zip(texts, labels, strict=True):
        r = route(model, text, min_confidence)
        bad += int(r.channel != "human" and r.intent != label)
    return bad / len(texts)
