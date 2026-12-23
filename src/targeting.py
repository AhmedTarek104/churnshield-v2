"""Compare model targeting with simple baselines on the held-out test set.

Reads data/processed/test_with_predictions.csv, so no model or training is needed.
Writes outputs/targeting_analysis.json and outputs/targeting_analysis.csv.

Baselines:
  - random:   call the same number of customers, picked at random
  - everyone: call every customer, no model
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PREDICTIONS = ROOT / "data" / "processed" / "test_with_predictions.csv"
OUTPUTS_DIR = ROOT / "outputs"

RETENTION_RATE = 0.30          # assumed share of contacted churners who stay
CALL_BUDGETS = [100, 200, 300, 400, 500, 1000]
CONTACT_COSTS = [10, 25, 50, 100, 150, 200]
HEADLINE_BUDGET = 400


def capacity_table(proba, y, saved_per_churner, cost, budgets):
    """Churners reached when only a fixed number of customers can be called."""
    order = np.argsort(-proba, kind="stable")
    rows = []
    for k in budgets:
        reached = int(y[order[:k]].sum())
        random_reached = k * y.mean()
        rows.append({
            "calls": k,
            "churners_reached": reached,
            "share_of_churners": round(reached / y.sum(), 4),
            "random_churners_reached": round(random_reached, 1),
            "lift_vs_random": round(reached / random_reached, 2),
            "net_value": round(reached * saved_per_churner - k * cost, 2),
        })
    return rows


def everyone_net(y, saved_per_churner, cost):
    """Net value of calling every customer without a model."""
    return y.sum() * saved_per_churner - len(y) * cost


def threshold_net(proba, y, threshold, saved_per_churner, cost):
    """Net value of calling every customer at or above a probability threshold."""
    called = proba >= threshold
    return y[called].sum() * saved_per_churner - called.sum() * cost


def main():
    df = pd.read_csv(PREDICTIONS)
    proba, y = df["churn_probability"].to_numpy(), df["Exited"].to_numpy()
    saved = df["clv_estimated"].mean() * RETENTION_RATE

    capacity = capacity_table(proba, y, saved, CONTACT_COSTS[0], CALL_BUDGETS)
    # Best threshold per cost is chosen on the test set, so it is an upper bound for the model.
    costs = []
    for cost in CONTACT_COSTS:
        best = max(threshold_net(proba, y, t, saved, cost) for t in np.arange(0, 1, 0.01))
        costs.append({
            "cost_per_contact": cost,
            "everyone_net": round(everyone_net(y, saved, cost), 2),
            "model_best_case_net": round(best, 2),
        })

    result = {
        "customers": len(df),
        "churners": int(y.sum()),
        "retention_rate_assumed": RETENTION_RATE,
        "headline": next(r for r in capacity if r["calls"] == HEADLINE_BUDGET),
        "capacity": capacity,
        "contact_cost": costs,
    }
    OUTPUTS_DIR.mkdir(exist_ok=True)
    with open(OUTPUTS_DIR / "targeting_analysis.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    pd.DataFrame(capacity).to_csv(OUTPUTS_DIR / "targeting_analysis.csv", index=False)

    print(pd.DataFrame(capacity).to_string(index=False))
    print(pd.DataFrame(costs).to_string(index=False))


if __name__ == "__main__":
    main()
