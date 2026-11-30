from dataclasses import replace
from datetime import datetime, timedelta
from unittest import TestCase

from src.run import build_defense
from src.simulator.traffic import DecisionRequest


def request(seconds=0):
    return DecisionRequest(
        timestamp=datetime(2026, 1, 1) + timedelta(seconds=seconds),
        user_id="user",
        device_id="device",
        ip_address="192.0.2.1",
        ip_country="US",
        destination_id="destination",
        destination_country="US",
        request_id=0,
    )


def limit(threshold=2, window_seconds=60):
    return {"threshold": threshold, "window_seconds": window_seconds}


def rate_limiter(**limits):
    return build_defense("rate_limit", {"rate_limit": {"limits": limits}}, {})


class RateLimitTests(TestCase):
    def test_each_key_counts_only_its_own_prior_attempts(self):
        fields = {
            "ip": "ip_address",
            "account": "user_id",
            "device": "device_id",
            "destination": "destination_id",
        }
        for key, field in fields.items():
            with self.subTest(key=key):
                defense = rate_limiter(**{key: limit()})
                event = request()

                first = defense.decide(event)
                second = defense.decide(event)
                third = defense.decide(event)
                fourth = defense.decide(event)
                other = defense.decide(replace(event, **{field: "different"}))

                self.assertEqual(
                    [decision.allow for decision in (first, second, third, fourth, other)],
                    [True, True, False, False, True],
                )
                self.assertEqual([third.score, fourth.score, other.score], [1.0, 1.5, 0.0])
                self.assertEqual(third.reason, f"rate_limit:{key}")

    def test_all_enabled_limits_observe_each_attempt_at_their_own_windows(self):
        defense = rate_limiter(ip=limit(1, 10), device=limit(2, 60))

        self.assertTrue(defense.decide(request(0)).allow)
        self.assertEqual(defense.decide(request(1)).reason, "rate_limit:ip")
        third = defense.decide(replace(request(11), ip_address="192.0.2.2"))

        self.assertFalse(third.allow)
        self.assertEqual(third.score, 1.0)
        self.assertEqual(third.reason, "rate_limit:device")

    def test_requests_at_exact_window_boundary_expire(self):
        defense = rate_limiter(ip=limit(1, 10))

        self.assertTrue(defense.decide(request(0)).allow)
        self.assertTrue(defense.decide(request(10)).allow)
        self.assertFalse(defense.decide(request(19)).allow)

    def test_strongest_limit_determines_reason_and_ties_are_stable(self):
        defense = rate_limiter(device=limit(1), ip=limit(1))
        defense.decide(request())
        defense.decide(replace(request(), device_id="different"))

        strongest = defense.decide(request())
        self.assertEqual(strongest.score, 2.0)
        self.assertEqual(strongest.reason, "rate_limit:ip")

        other = rate_limiter(device=limit(1), ip=limit(1))
        other.decide(request())
        self.assertEqual(other.decide(request()).reason, "rate_limit:ip")

    def test_each_defense_starts_with_fresh_history(self):
        first = rate_limiter(account=limit(1))
        first.decide(request())
        self.assertFalse(first.decide(request()).allow)

        second = rate_limiter(account=limit(1))
        self.assertTrue(second.decide(request()).allow)

    def test_out_of_order_request_does_not_update_counts(self):
        defense = rate_limiter(ip=limit(2))
        defense.decide(request(10))

        with self.assertRaisesRegex(ValueError, "timestamp order"):
            defense.decide(request(9))

        decision = defense.decide(request(11))
        self.assertTrue(decision.allow)
        self.assertEqual(decision.score, 0.5)

    def test_invalid_configuration_is_reported_at_construction(self):
        invalid = [
            ({}, "rate_limit.limits"),
            ({"limits": {}}, "rate_limit.limits"),
            ({"limits": {"email": limit()}}, "email"),
            ({"limits": {"ip": None}}, "rate_limit.limits.ip"),
            ({"limits": {"ip": {"threshold": 2}}}, "window_seconds"),
            ({"limits": {"ip": limit(threshold=True)}}, "threshold"),
            ({"limits": {"ip": limit(threshold=0)}}, "threshold"),
            ({"limits": {"ip": limit(window_seconds=-1)}}, "window_seconds"),
            ({"limits": {"ip": limit(window_seconds=1.5)}}, "window_seconds"),
        ]
        for config, error in invalid:
            with self.subTest(config=config), self.assertRaisesRegex(ValueError, error):
                build_defense("rate_limit", {"rate_limit": config}, {})

    def test_validation_cutoff_can_freeze_a_different_operating_point(self):
        from src.defenses.baseline import Limit, RateLimitDefense

        defense = RateLimitDefense({"account": Limit(1, 60)}, cutoff=2.0)
        self.assertTrue(defense.decide(request()).allow)
        self.assertTrue(defense.decide(request()).allow)
        self.assertFalse(defense.decide(request()).allow)

        allow_all = RateLimitDefense({"account": Limit(1, 60)}, cutoff=float("inf"))
        self.assertTrue(all(allow_all.decide(request()).allow for _ in range(3)))

    def test_device_only_settings_match_legacy_decisions(self):
        legacy = build_defense("device_count", {"device_count": {"threshold": 2}}, {})
        configurable = rate_limiter(device=limit(2, 3600))
        events = [request(0), request(1), request(2), request(3600), request(3602)]

        self.assertEqual(
            [configurable.decide(event).allow for event in events],
            [legacy.decide(event).allow for event in events],
        )
