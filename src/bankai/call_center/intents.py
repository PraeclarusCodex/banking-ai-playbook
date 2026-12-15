"""Intent classification for Turkish and English banking customer messages.

A character n-gram TF-IDF + logistic regression baseline: fast, cheap, explainable, robust to
Turkish suffixes and typos. In production it is the first gate in front of an LLM: it routes
the easy 80% and tells the LLM (or the human) what the conversation is about.
"""

from __future__ import annotations

import random

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline

_TEMPLATES: dict[str, list[str]] = {
    "card_lost_stolen": [
        "kartımı kaybettim",
        "kredi kartım çalındı",
        "kartım kayıp hemen kapatın",
        "banka kartımı bulamıyorum bloke koyun",
        "kartımı atmde unuttum",
        "cüzdanım çalındı kartları iptal etmek istiyorum",
        "i lost my card",
        "my credit card was stolen",
        "please block my card",
    ],
    "balance_inquiry": [
        "hesap bakiyem ne kadar",
        "bakiyemi öğrenmek istiyorum",
        "vadesiz hesabımda ne kadar para var",
        "kart borcum ne kadar",
        "hesabımda kalan para",
        "güncel bakiye bilgisi",
        "what is my balance",
        "how much money is in my account",
    ],
    "loan_application": [
        "ihtiyaç kredisi çekmek istiyorum",
        "konut kredisi faiz oranları nedir",
        "kredi başvurusu yapmak istiyorum",
        "taşıt kredisi için ne gerekli",
        "kaç ay vadeli kredi alabilirim",
        "kredi notum krediye yeter mi",
        "i want to apply for a loan",
        "what is the mortgage rate",
    ],
    "transaction_dispute": [
        "tanımadığım bir harcama var",
        "kartımdan bilgim dışında para çekilmiş",
        "bu işlemi ben yapmadım itiraz etmek istiyorum",
        "iki kez ücret alınmış",
        "ekstremde bilmediğim bir ödeme görünüyor",
        "yapmadığım alışveriş için para iadesi",
        "there is a charge i don't recognise",
        "i want to dispute a transaction",
    ],
    "password_reset": [
        "şifremi unuttum",
        "mobil uygulamaya giriş yapamıyorum",
        "internet bankacılığı şifresi bloke oldu",
        "sms şifresi gelmiyor",
        "parolamı sıfırlamak istiyorum",
        "uygulama hatalı şifre diyor",
        "i forgot my password",
        "i cannot log in to the app",
    ],
    "complaint": [
        "şubede çok kötü muamele gördüm şikayet etmek istiyorum",
        "aylardır sorunum çözülmedi",
        "hesap işletim ücreti haksız yere kesildi",
        "müşteri hizmetlerine ulaşamıyorum rezalet",
        "memnun değilim yöneticiyle görüşmek istiyorum",
        "bankanızdan çok şikayetçiyim",
        "i want to file a complaint",
        "this is unacceptable service",
    ],
    "fx_and_transfer": [
        "döviz kuru ne kadar",
        "yurtdışına para göndermek istiyorum",
        "eft havale saatleri nedir",
        "swift kodu nedir",
        "dolar almak istiyorum",
        "iban ile para transferi",
        "how do i send money abroad",
        "what is the euro exchange rate",
    ],
}
INTENTS = sorted(_TEMPLATES)

_PREFIX = ["", "merhaba ", "iyi günler ", "hello ", "acil ", "lütfen yardım ", "hi, "]
_SUFFIX = ["", " teşekkürler", " lütfen", " please", "?", " acil", " yardımcı olur musunuz"]


def _noise(text: str, rng: random.Random) -> str:
    """Drop Turkish diacritics or a character now and then, as real chat users do."""
    if rng.random() < 0.3:
        text = text.translate(str.maketrans("çğıöşü", "cgiosu"))
    if rng.random() < 0.2 and len(text) > 6:
        i = rng.randrange(len(text))
        text = text[:i] + text[i + 1 :]
    return text


def make_utterances(
    n_per_intent: int = 120, split: str = "all", seed: int = 0
) -> tuple[list[str], list[str]]:
    """Noisy utterances built from the templates.

    ``split="test"`` uses only the second template of each intent (a Turkish phrasing) and
    ``split="train"`` all the others, so the test set measures generalisation to a phrasing
    the model never saw.
    A random split of template-generated text would score ~100% and mean nothing.
    """
    rng = random.Random(seed)
    texts, labels = [], []
    for intent, all_base in _TEMPLATES.items():
        base = {"all": all_base, "train": all_base[:1] + all_base[2:], "test": all_base[1:2]}[split]
        for _ in range(n_per_intent):
            t = rng.choice(_PREFIX) + rng.choice(base) + rng.choice(_SUFFIX)
            texts.append(_noise(t, rng))
            labels.append(intent)
    return texts, labels


def train_intent_model(texts: list[str], labels: list[str]) -> Pipeline:
    return make_pipeline(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True),
        LogisticRegression(max_iter=2000),
    ).fit(texts, labels)
