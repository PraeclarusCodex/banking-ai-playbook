from sklearn.metrics import classification_report

from bankai.call_center import make_utterances, route, train_intent_model, unsafe_rate

if __name__ == "__main__":
    xtr, ytr = make_utterances(split="train")
    xte, yte = make_utterances(n_per_intent=40, split="test", seed=1)
    model = train_intent_model(xtr, ytr)
    print("== Contact-centre intent model (test = phrasings never seen in training) ==")
    print(classification_report(yte, model.predict(xte), digits=3, zero_division=0))
    print("confidence threshold -> share automated / share automated AND wrong")
    for t in (0.3, 0.35, 0.4, 0.45):
        auto = sum(route(model, x, t).channel != "human" for x in xte) / len(xte)
        print(f"  {t:.2f}  ->  {auto:6.1%} / {unsafe_rate(model, xte, yte, t):5.1%}")
    print()
    for msg in [
        "kartim calindi hemen kapatin",
        "bakiyemi ogrenebilir miyim",
        "bu harcamayı ben yapmadım",
        "konut kredisi almak istiyorum",
        "telefonuma şüpheli bir link geldi dolandırıcılık mı",
        "merhaba",
    ]:
        r = route(model, msg)
        print(f"{msg[:45]:<46} -> {r.channel:<12} {r.priority:<7} {r.intent} ({r.reason})")
