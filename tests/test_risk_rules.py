from dataclasses import replace
from datetime import datetime, timedelta
from unittest import TestCase

from src.defenses.features import SIGNAL_FIELDS, RequestHistory
from src.defenses.rules import RiskRulesDefense, Rule
from src.run import build_defense, simulate
from src.simulator.traffic import DecisionRequest


def request(seconds=0, **fields):
    return DecisionRequest(**{
        "timestamp": datetime(2026, 1, 1) + timedelta(seconds=seconds),
        "user_id": "user",
        "device_id": "device",
        "ip_address": "192.0.2.1",
        "ip_country": "US",
        "destination_id": "destination",
        "destination_country": "US",
        "request_id": 0,
        **fields,
    })


def unique_sender(index, seconds=0, **fields):
    """A different user, device, and IP for each index."""
    return request(
        seconds,
        user_id=f"user_{index}",
        device_id=f"device_{index}",
        ip_address=f"198.51.100.{index}",
        **fields,
    )


def rule(threshold=2, window_seconds=60, weight=1.0):
    return {"threshold": threshold, "window_seconds": window_seconds, "weight": weight}


def detector(cutoff=1.0, **rules):
    return build_defense("risk_rules", {"risk_rules": {"cutoff": cutoff, "rules": rules}}, {})


class RequestHistoryTests(TestCase):
    def test_each_signal_counts_only_prior_requests_with_its_own_value(self):
        history = RequestHistory({signal: timedelta(minutes=1) for signal in SIGNAL_FIELDS})
        zero = dict.fromkeys(SIGNAL_FIELDS, 0)

        self.assertEqual(history.observe(request()), zero)
        self.assertEqual(history.observe(request()), dict.fromkeys(SIGNAL_FIELDS, 1))
        for signal, field in SIGNAL_FIELDS.items():
            with self.subTest(signal=signal):
                # Changing every field gives an unrelated request; restoring one
                # field shows that signal alone counts the earlier requests.
                unrelated = {name: f"other-{signal}" for name in SIGNAL_FIELDS.values()}
                unrelated[field] = getattr(request(), field)
                counts = history.observe(request(**unrelated))
                self.assertEqual(counts, {**zero, signal: 2})

    def test_each_signal_uses_its_own_window_and_boundary_expires(self):
        history = RequestHistory({"ip": timedelta(seconds=10), "device": timedelta(seconds=60)})

        history.observe(request(0))
        self.assertEqual(history.observe(request(9)), {"ip": 1, "device": 1})
        self.assertEqual(history.observe(request(10)), {"ip": 1, "device": 2})  # t=0 is exactly 10s old
        self.assertEqual(history.observe(request(60)), {"ip": 0, "device": 2})  # t=0 is exactly 60s old

    def test_only_enabled_signals_are_reported(self):
        history = RequestHistory({"destination_country": timedelta(seconds=5)})
        self.assertEqual(history.observe(request()), {"destination_country": 0})

    def test_rejects_out_of_order_requests_without_updating_history(self):
        history = RequestHistory({"ip": timedelta(seconds=60), "account": timedelta(seconds=60)})
        history.observe(request(10))

        with self.assertRaisesRegex(ValueError, "timestamp order"):
            history.observe(request(9))
        self.assertEqual(history.observe(request(11)), {"ip": 1, "account": 1})

    def test_geo_mismatch_counts_prior_cross_border_requests_from_the_same_ip(self):
        history = RequestHistory({"geo_mismatch": timedelta(seconds=60)})
        abroad = {"destination_country": "LV"}

        self.assertEqual(history.observe(request(0, **abroad)), {"geo_mismatch": 0})
        self.assertEqual(history.observe(request(1)), {"geo_mismatch": 0})  # same-country request
        self.assertEqual(history.observe(request(2, destination_country="GB")), {"geo_mismatch": 1})
        self.assertEqual(history.observe(request(3, ip_address="other", **abroad)), {"geo_mismatch": 0})
        self.assertEqual(history.observe(request(4, **abroad)), {"geo_mismatch": 2})
        self.assertEqual(history.observe(request(60, **abroad)), {"geo_mismatch": 2})  # t=0 expired

    def test_rejects_unknown_signal(self):
        with self.assertRaisesRegex(ValueError, "email"):
            RequestHistory({"email": timedelta(seconds=60)})


class RiskScoreTests(TestCase):
    def test_contribution_ramps_linearly_then_caps_at_weight(self):
        defense = detector(cutoff=float("inf"), ip=rule(threshold=4, weight=0.8))
        scores = [defense.decide(request()).score for _ in range(7)]
        self.assertEqual(scores, [0.0, 0.2, 0.4, 0.6, 0.8, 0.8, 0.8])

    def test_score_sums_weighted_contributions(self):
        defense = RiskRulesDefense(
            {"ip": Rule(4, 60, 0.6), "device": Rule(2, 60, 0.3), "destination": Rule(1, 60, 0.25)},
            cutoff=float("inf"),
        )
        self.assertEqual(defense.contributions({"ip": 2, "device": 1, "destination": 5}),
                         {"ip": 0.3, "device": 0.15, "destination": 0.25})

        defense.decide(request())
        # Second request: ip 0.6 * 1/4 + device 0.3 * 1/2 + destination 0.25 * 1
        self.assertAlmostEqual(defense.decide(request()).score, 0.15 + 0.15 + 0.25)

    def test_float_noise_does_not_miss_the_cutoff(self):
        defense = detector(ip=rule(1, weight=0.1), device=rule(1, weight=0.2), account=rule(1, weight=0.7))
        defense.decide(request())
        decision = defense.decide(request())
        self.assertEqual(decision.score, 1.0)
        self.assertFalse(decision.allow)

    def test_block_reason_names_top_contributor_with_stable_ties(self):
        defense = detector(ip=rule(1, weight=0.4), device=rule(1, weight=0.7))
        defense.decide(request())
        decision = defense.decide(request())
        self.assertFalse(decision.allow)
        self.assertEqual(decision.reason, "risk_rules:device")

        # Equal contributions: the earlier signal in SIGNAL_FIELDS order wins.
        tied = detector(destination=rule(1, weight=0.5), ip=rule(1, weight=0.5))
        tied.decide(request())
        self.assertEqual(tied.decide(request()).reason, "risk_rules:ip")

    def test_allowed_requests_have_score_but_no_reason(self):
        defense = detector(ip=rule(2, weight=1.0))
        defense.decide(request())
        decision = defense.decide(request())
        self.assertTrue(decision.allow)
        self.assertEqual((decision.score, decision.reason), (0.5, ""))


class BlockingTests(TestCase):
    def test_repeated_requests_from_one_source_are_blocked(self):
        defense = detector(ip=rule(3, weight=0.5), device=rule(3, weight=0.5))
        decisions = [defense.decide(request(i)) for i in range(5)]
        self.assertEqual([d.allow for d in decisions], [True, True, True, False, False])
        self.assertEqual(decisions[3].reason, "risk_rules:ip")

    def test_single_saturated_signal_below_cutoff_is_allowed(self):
        defense = detector(ip=rule(1, weight=0.5), device=rule(1, weight=0.5))
        defense.decide(request())
        decision = defense.decide(replace(request(), device_id="other-device"))
        self.assertEqual((decision.allow, decision.score), (True, 0.5))

    def test_requests_are_allowed_again_after_the_window(self):
        defense = detector(account=rule(1, window_seconds=60, weight=1.0))
        self.assertTrue(defense.decide(request(0)).allow)
        self.assertFalse(defense.decide(request(59)).allow)
        self.assertFalse(defense.decide(request(60)).allow)  # t=59 still counts
        self.assertTrue(defense.decide(request(120)).allow)   # t=60 is exactly 60s old

    def test_blocked_attempts_count_toward_later_decisions(self):
        defense = detector(account=rule(2, window_seconds=60, weight=1.0))
        scores = [defense.decide(request(i)).score for i in range(4)]
        self.assertEqual(scores, [0.0, 0.5, 1.0, 1.0])

    def test_legitimate_users_sharing_a_busy_destination_are_allowed(self):
        # Many distinct users send to one shared number (e.g. a pooled business
        # line) in one busy destination country.
        defense = detector(
            ip=rule(3, 300, 0.5), device=rule(3, 3600, 0.5), account=rule(3, 3600, 0.5),
            destination=rule(3, 3600, 0.5), destination_country=rule(10, 300, 0.25),
        )
        decisions = [defense.decide(unique_sender(i, seconds=i)) for i in range(50)]
        self.assertTrue(all(d.allow for d in decisions))
        self.assertEqual(decisions[-1].score, 0.75)  # destination + country saturated

    def test_repeat_sender_to_a_busy_destination_is_blocked(self):
        defense = detector(
            device=rule(3, 3600, 0.5), destination=rule(3, 3600, 0.5),
        )
        for i in range(20):
            defense.decide(unique_sender(i, seconds=i))
        decisions = [defense.decide(unique_sender(99, seconds=100 + i)) for i in range(4)]
        self.assertEqual([d.allow for d in decisions], [True, True, True, False])
        self.assertEqual(decisions[-1].reason, "risk_rules:device")

    def test_repeated_cross_border_requests_from_one_ip_are_blocked(self):
        defense = detector(ip=rule(10, 3600, 0.5), geo_mismatch=rule(2, 3600, 0.5))
        # One traveler requesting a code from abroad is allowed.
        self.assertTrue(defense.decide(unique_sender(1, destination_country="LV")).allow)

        # One IP sending to other countries for many accounts is blocked.
        pumping = [
            defense.decide(request(i, user_id=f"user_{i}", device_id=f"device_{i}", destination_country="LV"))
            for i in range(1, 12)
        ]
        self.assertEqual([d.allow for d in pumping].index(False), 10)
        self.assertEqual(pumping[10].reason, "risk_rules:ip")  # tie: ip comes first

        # The same volume within one country leaves the geo rule at zero.
        domestic = detector(ip=rule(10, 3600, 0.5), geo_mismatch=rule(2, 3600, 0.5))
        decisions = [domestic.decide(request(i, user_id=f"user_{i}")) for i in range(12)]
        self.assertTrue(all(d.allow for d in decisions))
        self.assertEqual(decisions[-1].score, 0.5)

    def test_zero_weight_rule_never_contributes(self):
        defense = detector(ip=rule(1, weight=0), device=rule(5, weight=1.0))
        for _ in range(3):
            decision = defense.decide(request())
        self.assertEqual((decision.allow, decision.score), (True, 0.4))


class ReplayIndependenceTests(TestCase):
    def test_each_detector_starts_with_fresh_history(self):
        events = [request(i) for i in range(4)]
        first = detector(account=rule(2, weight=1.0))
        first_run = [first.decide(e) for e in events]

        second = detector(account=rule(2, weight=1.0))
        self.assertEqual([second.decide(e) for e in events], first_run)

    def test_runner_replays_each_scenario_with_independent_state(self):
        scenario = {"type": "high_volume", "number_of_attackers": 2, "requests_per_attacker": 30}
        cfg = {
            "simulation": {"duration_hours": 1, "random_seed": 3},
            "users": {"number": 30},
            "legitimate_traffic": {"average_requests_per_user_per_day": 24},
            "attacks": [{**scenario, "name": "first"}, {**scenario, "name": "second"}],
            "defenses": ["none", "risk_rules"],
            "risk_rules": {"rules": {"device": rule(3, 3600, 0.5), "account": rule(3, 3600, 0.5)}},
            "cost": {"default_sms_cost": 0.01},
        }
        rows = [r for r in simulate(cfg) if r["defense"] == "risk_rules"]
        decisions = {
            name: [(r["request_id"], r["allowed"], r["score"], r["reason"]) for r in rows if r["scenario"] == name]
            for name in ("first", "second")
        }
        self.assertTrue(any(not allowed for _, allowed, _, _ in decisions["first"]))
        self.assertEqual(decisions["first"], decisions["second"])
        # Every request the none baseline sees also reaches risk_rules.
        self.assertEqual(len(rows) * 2, len(simulate(cfg)))


class ConfigurationTests(TestCase):
    def test_cutoff_defaults_to_one(self):
        defense = build_defense("risk_rules", {"risk_rules": {"rules": {"ip": rule(1, weight=1.0)}}}, {})
        defense.decide(request())
        self.assertFalse(defense.decide(request()).allow)

    def test_passed_cutoff_overrides_configured_cutoff(self):
        config = {"rules": {"ip": rule(1, weight=1.0)}, "cutoff": 5.0}

        configured = RiskRulesDefense.from_config(config)
        configured.decide(request())
        self.assertTrue(configured.decide(request()).allow)  # score 1.0 < 5.0

        calibrated = RiskRulesDefense.from_config(config, cutoff=1.0)
        calibrated.decide(request())
        self.assertFalse(calibrated.decide(request()).allow)  # score 1.0 >= 1.0

        with self.assertRaisesRegex(ValueError, "cutoff"):
            RiskRulesDefense.from_config(config, cutoff=-1)

    def test_shipped_config_builds(self):
        from src.run import load_config

        cfg = load_config("config/expanded_comparison.yaml")
        self.assertIn("risk_rules", cfg["defenses"])
        self.assertIsInstance(build_defense("risk_rules", cfg, {}), RiskRulesDefense)

    def test_invalid_configuration_is_reported_at_construction(self):
        invalid = [
            (None, "risk_rules.rules"),
            ({}, "risk_rules.rules"),
            ({"rules": {}}, "at least one rule"),
            ({"rules": {"ip": rule()}, "extra": 1}, "risk_rules.rules"),
            ({"rules": []}, "mapping"),
            ({"rules": {"email": rule()}}, "email"),
            ({"rules": {"ip": None}}, "risk_rules.rules.ip"),
            ({"rules": {"ip": {"threshold": 2, "window_seconds": 60}}}, "weight"),
            ({"rules": {"ip": rule(threshold=0)}}, "threshold"),
            ({"rules": {"ip": rule(threshold=True)}}, "threshold"),
            ({"rules": {"ip": rule(window_seconds=0)}}, "window_seconds"),
            ({"rules": {"ip": rule(weight=-0.1)}}, "weight"),
            ({"rules": {"ip": rule(weight=float("inf"))}}, "weight"),
            ({"rules": {"ip": rule(weight="1")}}, "weight"),
            ({"rules": {"ip": rule()}, "cutoff": -1}, "cutoff"),
            ({"rules": {"ip": rule()}, "cutoff": "1"}, "cutoff"),
        ]
        for config, error in invalid:
            with self.subTest(config=config), self.assertRaisesRegex(ValueError, error):
                build_defense("risk_rules", {"risk_rules": config}, {})
