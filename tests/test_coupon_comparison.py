import unittest

from compare_coupon_policies import evaluate, fixed_campaign
from project_pipeline import ProjectConfig


class FixedCouponTest(unittest.TestCase):
    def test_coupon_falls_back_after_realized_spend(self):
        class Environment:
            def coupon_value(self, action):
                return 3

            def step(self, user, action):
                return float(user), 2 if action else 0, 0

            def expected_reward(self, user, action):
                return 1 if action else 0

        rows = fixed_campaign(Environment(), "coupon", [0, 1, 2], 4)
        self.assertEqual(rows.tolist(), [[1, 0, 2], [0, 1, 0], [0, 2, 0]])

    def test_small_matched_campaign_preserves_budget_and_window(self):
        result = evaluate(ProjectConfig(users=10, steps=12, budget=20), window=5, seeds=2)
        self.assertEqual(result["config"]["final_window"], 5)
        self.assertEqual([row["policy_seed"] for row in result["per_seed"]], [0, 1])
        for row in result["per_seed"]:
            for policy in ("shared", "fixed"):
                self.assertLessEqual(row[policy]["campaign_cost"], 20)
        self.assertAlmostEqual(
            result["means"]["fixed"]["final_expected_reward"],
            sum(row["fixed"]["final_expected_reward"] for row in result["per_seed"]) / 2,
        )
