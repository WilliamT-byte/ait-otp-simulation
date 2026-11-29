from unittest import TestCase

from src.run import simulate, summarize

CONFIG = {
    "simulation": {"duration_hours": 2, "random_seed": 7},
    "users": {"number": 100},
    "legitimate_traffic": {"average_requests_per_user_per_day": 24},
    "attacks": [
        {"name": "small", "type": "high_volume", "number_of_attackers": 3, "requests_per_attacker": 40},
    ],
    "defenses": ["none", "ml"],
    "ml": {"threshold": 0.5},
    "cost": {"default_sms_cost": 0.01, "sms_cost_per_country": {"US": 0.02}},
}


class PipelineTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = simulate(CONFIG)

    def test_every_request_gets_one_decision_per_defense_in_order(self):
        by_defense = {}
        for r in self.rows:
            by_defense.setdefault(r["defense"], []).append(r)

        self.assertEqual(set(by_defense), {"none", "ml"})
        none, ml = by_defense["none"], by_defense["ml"]
        self.assertEqual([r["request_id"] for r in none], list(range(len(none))))
        self.assertEqual([r["request_id"] for r in ml], list(range(len(ml))))
        self.assertEqual([r["timestamp"] for r in none], sorted(r["timestamp"] for r in none))
        self.assertEqual(sum(r["is_attack"] for r in none), 120)

    def test_no_defense_allows_everything_and_costs_use_destination(self):
        none = [r for r in self.rows if r["defense"] == "none"]
        self.assertTrue(all(r["allowed"] for r in none))
        for r in none:
            self.assertEqual(r["sms_cost"], 0.02 if r["destination_country"] == "US" else 0.01)

    def test_same_seed_is_reproducible(self):
        self.assertEqual(simulate(CONFIG), self.rows)

    def test_summary_has_a_line_per_scenario_and_defense(self):
        self.assertEqual(len(summarize(self.rows).splitlines()), 3)
