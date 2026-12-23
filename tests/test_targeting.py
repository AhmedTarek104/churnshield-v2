import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import targeting  # noqa: E402


class Targeting(unittest.TestCase):
    def test_capacity_table(self):
        row = targeting.capacity_table(np.array([0.9, 0.8, 0.2, 0.1]), np.array([1, 0, 1, 0]), 100, 10, [2])[0]
        self.assertEqual((row["churners_reached"], row["share_of_churners"], row["lift_vs_random"], row["net_value"]), (1, 0.5, 1.0, 80))

    def test_threshold_zero_is_the_same_as_everyone(self):
        proba, y = np.array([0.0, 0.5, 1.0]), np.array([0, 1, 1])
        self.assertEqual(targeting.threshold_net(proba, y, 0, 50, 5), targeting.everyone_net(y, 50, 5))

    def test_published_numbers_match_the_saved_predictions(self):
        df = pd.read_csv(targeting.PREDICTIONS)
        saved = json.loads((ROOT / "outputs" / "targeting_analysis.json").read_text(encoding="utf-8"))
        value = df.clv_estimated.mean() * targeting.RETENTION_RATE
        now = targeting.capacity_table(df.churn_probability.to_numpy(), df.Exited.to_numpy(), value, targeting.CONTACT_COSTS[0], targeting.CALL_BUDGETS)
        self.assertEqual([r["churners_reached"] for r in now], [r["churners_reached"] for r in saved["capacity"]])


if __name__ == "__main__":
    unittest.main()
