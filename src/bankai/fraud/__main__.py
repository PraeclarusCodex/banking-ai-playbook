from bankai.fraud import make_transactions, train_and_evaluate

if __name__ == "__main__":
    r = train_and_evaluate(make_transactions())
    print("== Fraud detection (synthetic card transactions) ==")
    print(f"test fraud rate        {r.test_fraud_rate:.3%}")
    print(f"PR-AUC                 {r.pr_auc:.3f}   (random model ~ fraud rate)")
    print(f"ROC-AUC                {r.roc_auc:.3f}")
    print(f"recall @ {r.alert_budget:.0%} alerts   {r.recall_at_budget:.1%}")
    print(f"cost-optimal threshold {r.best_threshold:.3f}")
    print(f"loss without model     {r.cost_no_model:,.0f}")
    print(f"loss + review cost     {r.cost_with_model:,.0f}  ({r.cost_saving:.1%} saved)")
