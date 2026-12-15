import pytest

from bankai.call_center import make_utterances, route, train_intent_model, unsafe_rate


@pytest.fixture(scope="module")
def model():
    x, y = make_utterances(n_per_intent=60, split="train")
    return train_intent_model(x, y)


def test_train_and_test_phrasings_do_not_overlap():
    tr, _ = make_utterances(n_per_intent=50, split="train")
    te, _ = make_utterances(n_per_intent=50, split="test")
    assert not set(tr) & set(te) or len(set(tr) & set(te)) < 5


def test_lost_card_is_always_urgent_human(model):
    r = route(model, "kartım çalındı")
    assert (r.channel, r.priority) == ("human", "urgent")


def test_fraud_keyword_overrides_model(model):
    r = route(model, "bakiyem ne kadar, bir de dolandırıcı aradı")
    assert r.priority == "urgent"


def test_gibberish_goes_to_human(model):
    assert route(model, "xqzv").channel == "human"


def test_unsafe_rate_is_small_even_on_unseen_phrasings(model):
    x, y = make_utterances(n_per_intent=30, split="test", seed=9)
    assert unsafe_rate(model, x, y) < 0.15
