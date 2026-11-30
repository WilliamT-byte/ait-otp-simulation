from dataclasses import replace
from datetime import datetime, timedelta
from unittest import TestCase
from unittest.mock import patch

from experiments.evaluate_holdout import evaluate
from experiments.ml_pipeline import fit_comparison
from src.defenses.baseline import DeviceCountDefense, NoDefense
from src.run import generate_traffic, replay, simulate, summarize
from src.simulator.traffic import SMSGateway

CONFIG = {
    "simulation": {"duration_hours": 2, "random_seed": 7},
    "users": {"number": 100},
    "legitimate_traffic": {"average_requests_per_user_per_day": 24},
    "attacks": [
        {"name": "small", "type": "high_volume", "number_of_attackers": 3, "requests_per_attacker": 40},
    ],
    "defenses": ["none", "ml", "device_count"],
    "ml": {"threshold": 0.5},
    "cost": {"default_sms_cost": 0.01, "sms_cost_per_country": {"US": 0.02}},
}


class PipelineTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = simulate(CONFIG)

    def test_every_request_gets_one_decision_per_defense_in_order(self):
        none = [r for r in self.rows if r["defense"] == "none"]
        self.assertEqual(
            [(r["request_id"], r["defense"]) for r in self.rows],
            [(request_id, name) for request_id in range(len(none)) for name in CONFIG["defenses"]],
        )
        timestamps = [r["timestamp"] for r in self.rows]
        self.assertEqual(timestamps, sorted(timestamps))
        self.assertEqual(sum(r["is_attack"] for r in none), 120)

    def test_device_count_blocks_after_two_prior_attempts(self):
        rows = [r for r in self.rows if r["defense"] == "device_count"]
        history = {}
        self.assertTrue(any(not r["allowed"] for r in rows))
        for row in rows:
            attempts = history.setdefault(row["device_id"], [])
            count = sum((row["timestamp"] - ts).total_seconds() < 3600 for ts in attempts)
            self.assertEqual(row["allowed"], count < 2)
            self.assertEqual(row["reason"], "" if row["allowed"] else "device_requests_1h")
            attempts.append(row["timestamp"])

    def test_device_count_uses_configured_threshold(self):
        cfg = {**CONFIG, "defenses": ["device_count"], "device_count": {"threshold": 3}}
        rows = simulate(cfg)
        self.assertEqual({row["allowed"] for row in rows if row["score"] == 2}, {True})
        self.assertEqual({row["allowed"] for row in rows if row["score"] == 3}, {False})

    def test_replay_keeps_sends_and_observations_separate(self):
        cfg = {**CONFIG, "defenses": ["none", "device_count"]}
        gateways = []

        def make_gateway(*args):
            gateway = SMSGateway(*args)
            gateways.append(gateway)
            return gateway

        with (
            patch("src.run.SMSGateway", side_effect=make_gateway),
            patch.object(NoDefense, "observe", autospec=True) as none_observe,
            patch.object(DeviceCountDefense, "observe", autospec=True) as device_observe,
        ):
            rows = simulate(cfg)

        self.assertEqual(len(gateways), 2)
        self.assertGreater(gateways[0].sent, gateways[1].sent)
        for name, gateway, observe in zip(cfg["defenses"], gateways, [none_observe, device_observe]):
            allowed = [row for row in rows if row["defense"] == name and row["allowed"]]
            self.assertEqual(gateway.sent, len(allowed))
            self.assertAlmostEqual(gateway.total_cost, sum(row["sms_cost"] for row in allowed))
            self.assertEqual(
                [call.args[1].request_id for call in observe.call_args_list],
                [row["request_id"] for row in allowed],
            )

    def test_detector_sees_only_information_available_at_each_stage(self):
        original = generate_traffic(CONFIG, CONFIG["attacks"][0], 7)[0]
        requests = [
            original,
            replace(original, is_attack=not original.is_attack, verified=not original.verified),
        ]
        defense = NoDefense()
        gateway = SMSGateway({}, 0.01)
        with (
            patch.object(defense, "decide", wraps=defense.decide) as decide,
            patch.object(defense, "observe", wraps=defense.observe) as observe,
        ):
            rows = replay(requests, [(defense, gateway)], "small")

        decision_inputs = [call.args[0] for call in decide.call_args_list]
        expected = vars(original).copy()
        del expected["is_attack"], expected["verified"]
        self.assertEqual([vars(req) for req in decision_inputs], [expected, expected])
        self.assertEqual(
            [call.args for call in observe.call_args_list],
            [
                (view, request.verified) for view, request in zip(decision_inputs, requests)
            ],
        )
        self.assertEqual([row["is_attack"] for row in rows], [req.is_attack for req in requests])
        self.assertEqual([row["verified"] for row in rows], [req.verified for req in requests])

    def test_no_defense_allows_everything_and_costs_use_destination(self):
        none = [r for r in self.rows if r["defense"] == "none"]
        self.assertTrue(all(r["allowed"] for r in none))
        for r in none:
            self.assertEqual(r["sms_cost"], 0.02 if r["destination_country"] == "US" else 0.01)

    def test_same_seed_is_reproducible(self):
        self.assertEqual(simulate(CONFIG), self.rows)

    def test_realistic_profile_replays_configured_retries_and_second_devices(self):
        cfg = {
            **CONFIG,
            "defenses": ["none", "device_count"],
            "legitimate_traffic": {
                **CONFIG["legitimate_traffic"],
                "profile": "realistic",
                "verify_probability": 0,
                "retry_probability": 1,
                "two_device_fraction": 1,
                "primary_device_probability": 0,
            },
        }
        rows = simulate(cfg)
        self.assertEqual(rows, simulate(cfg))
        legitimate = [r for r in rows if r["defense"] == "none" and not r["is_attack"]]
        self.assertTrue(legitimate)
        self.assertTrue(all(not r["verified"] and r["device_id"].endswith("_b") for r in legitimate))
        scenario = cfg["attacks"][0]
        self.assertEqual(
            [replace(r, request_id=-1) for r in generate_traffic(cfg, scenario, 7) if r.is_attack],
            [replace(r, request_id=-1) for r in generate_traffic(CONFIG, scenario, 7) if r.is_attack],
        )
        self.assertEqual(len(rows), 2 * (len(legitimate) + 120))

        cfg["legitimate_traffic"]["max_attempts"] = 1
        initial = [
            r for r in simulate(cfg) if r["defense"] == "none" and not r["is_attack"]
        ]
        self.assertGreater(len(legitimate), len(initial))
        self.assertLessEqual(len(legitimate), 2 * len(initial))

    def test_unknown_legitimate_traffic_profile_is_rejected(self):
        cfg = {
            **CONFIG,
            "legitimate_traffic": {**CONFIG["legitimate_traffic"], "profile": "unknown"},
        }
        with self.assertRaisesRegex(ValueError, "Unknown legitimate traffic profile"):
            generate_traffic(cfg, cfg["attacks"][0], 7)

    def test_shared_destinations_replay_both_classes_in_the_same_country_pools(self):
        realistic = {
            **CONFIG,
            "legitimate_traffic": {
                **CONFIG["legitimate_traffic"],
                "profile": "realistic",
                "verify_probability": 0,
                "retry_probability": 1,
            },
        }
        cfg = {
            **realistic,
            "simulation": {**realistic["simulation"], "shared_destinations_per_country": 3},
        }
        scenario = CONFIG["attacks"][0]
        original = generate_traffic(realistic, scenario, 7)
        shared = generate_traffic(cfg, scenario, 7)
        self.assertEqual(shared, generate_traffic(cfg, scenario, 7))
        self.assertEqual(original, [
            replace(request, destination_id=before.destination_id)
            for request, before in zip(shared, original, strict=True)
        ])

        countries = {}
        by_label = {False: set(), True: set()}
        mapping = {}
        for before, request in zip(original, shared, strict=True):
            country = request.destination_country
            countries.setdefault(country, set()).add(request.destination_id)
            by_label[request.is_attack].add(request.destination_id)
            key = (country, before.destination_id)
            self.assertEqual(mapping.setdefault(key, request.destination_id), request.destination_id)
        self.assertTrue(by_label[False] & by_label[True])
        self.assertTrue(all(len(ids) <= 3 for ids in countries.values()))
        self.assertEqual(sum(map(len, countries.values())), len(set.union(*countries.values())))

    def test_shared_destination_pool_requires_a_positive_integer(self):
        for value in (None, 0, -2, False, 1.5, "3"):
            cfg = {
                **CONFIG,
                "simulation": {**CONFIG["simulation"], "shared_destinations_per_country": value},
            }
            with self.subTest(value=value), self.assertRaisesRegex(
                ValueError, "shared_destinations_per_country"
            ):
                generate_traffic(cfg, cfg["attacks"][0], 7)

    def test_summary_has_a_line_per_scenario_and_defense(self):
        self.assertEqual(len(summarize(self.rows).splitlines()), 4)

    def test_summary_measures_simulated_time_to_first_blocked_attack(self):
        start = datetime(2026, 1, 1)
        outcomes = [
            # seconds, is_attack, allowed
            (1, False, False),
            (3, True, True),
            (6.5, True, False),
            (10, True, False),
            (11, False, True),
        ]
        rows = [
            {
                "scenario": "small",
                "defense": defense,
                "timestamp": start + timedelta(seconds=seconds),
                "is_attack": is_attack,
                "allowed": defense == "none" or allowed,
                "sms_cost": 0.01,
            }
            for defense in ("device_count", "none")
            for seconds, is_attack, allowed in reversed(outcomes)
        ]

        header, device_count, none = summarize(rows).splitlines()
        self.assertIn("first detection (s)", header)
        self.assertEqual(
            device_count.split(),
            ["small", "device_count", "66.67%", "50.00%", "3.50", "$0.02", "$0.03"],
        )
        self.assertEqual(
            none.split(), ["small", "none", "0.00%", "0.00%", "N/A", "$0.05", "$0.00"]
        )

    def test_summary_reports_zero_latency_for_immediate_detection(self):
        rows = [{
            "scenario": "small",
            "defense": "device_count",
            "timestamp": datetime(2026, 1, 1),
            "is_attack": True,
            "allowed": False,
            "sms_cost": 0.01,
        }]

        result = summarize(rows).splitlines()[1].split()
        self.assertEqual(result[4], "0.00")

    def test_summary_rounds_exact_totals_and_marks_missing_class_rates(self):
        attack = {
            "scenario": "small",
            "defense": "none",
            "timestamp": datetime(2026, 1, 1),
            "is_attack": True,
            "allowed": True,
            "sms_cost": 0.0075,
        }
        _header, result = summarize([attack, attack]).splitlines()

        self.assertEqual(
            result.split(), ["small", "none", "0.00%", "N/A", "N/A", "$0.02", "$0.00"]
        )


    def test_held_out_scenarios_reuse_calibration_with_fresh_history(self):
        scenario = CONFIG["attacks"][0]
        calibration = fit_comparison(
            train=generate_traffic(CONFIG, scenario, 80),
            validation=generate_traffic(CONFIG, scenario, 81),
            max_validation_fpr=0,
        )
        cfg = {**CONFIG, "attacks": [scenario, {**scenario, "name": "repeat"}]}
        with patch("src.defenses.ml.MLDefense.train", side_effect=AssertionError("retraining")):
            rows = evaluate(cfg, calibration)

        first = [{**row, "scenario": "repeat"} for row in rows if row["scenario"] == "small"]
        repeat = [row for row in rows if row["scenario"] == "repeat"]
        self.assertTrue(first)
        self.assertEqual(first, repeat)
        thresholds = {
            "ml": calibration.forest_threshold,
            "device_count": calibration.device_threshold,
        }
        for row in repeat:
            if row["defense"] in thresholds:
                self.assertEqual(row["allowed"], row["score"] < thresholds[row["defense"]])
