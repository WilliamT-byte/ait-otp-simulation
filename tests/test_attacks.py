from datetime import datetime, timedelta
from ipaddress import ip_address
from unittest import TestCase

from src.simulator.attacks import (
    generate_distributed_attack,
    generate_high_volume_attack,
    generate_low_and_slow_attack,
)
from src.simulator.users import generate_simulated_users


class AttackGeneratorTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.users = generate_simulated_users(1000, seed=17)

    def test_high_volume_respects_configured_intensity_and_labels(self):
        requests = generate_high_volume_attack(
            self.users,
            duration_hours=2,
            number_of_attackers=3,
            requests_per_attacker=7,
            seed=11,
        )

        self.assertEqual(len(requests), 21)
        self.assertEqual(len({request.user_id for request in requests}), 3)
        self.assertTrue(all(request.is_attack and not request.verified for request in requests))

    def test_same_seed_produces_identical_requests(self):
        kwargs = dict(
            duration_hours=3,
            number_of_attackers=4,
            requests_per_attacker=8,
            seed=22,
            timing_pattern="burst",
            burst_duration_fraction=0.2,
        )

        self.assertEqual(
            generate_high_volume_attack(self.users, **kwargs),
            generate_high_volume_attack(self.users, **kwargs),
        )

    def test_burst_pattern_stays_within_configured_window(self):
        start = datetime(2026, 1, 1)
        requests = generate_high_volume_attack(
            self.users,
            duration_hours=10,
            number_of_attackers=2,
            requests_per_attacker=20,
            seed=4,
            timing_pattern="burst",
            burst_duration_fraction=0.1,
        )

        for attacker in {request.user_id for request in requests}:
            times = [request.timestamp for request in requests if request.user_id == attacker]
            self.assertLessEqual((max(times) - min(times)).total_seconds(), 3600)
            self.assertGreaterEqual(min(times), start)
            self.assertLess(max(times), start + timedelta(hours=10))

    def test_distributed_generator_uses_valid_distinct_ipv4_sources(self):
        requests = generate_distributed_attack(
            self.users,
            duration_hours=1,
            number_of_attackers=1000,
            requests_per_attacker=1,
            seed=5,
        )

        addresses = {request.ip_address for request in requests}
        self.assertEqual(len(requests), 1000)
        self.assertEqual(len(addresses), 1000)
        self.assertTrue(all(ip_address(address).version == 4 for address in addresses))
        self.assertTrue(all(ip_address(address).is_private for address in addresses))

    def test_low_and_slow_uses_steady_intervals_and_optional_jitter(self):
        requests = generate_low_and_slow_attack(
            self.users,
            duration_hours=4,
            number_of_attackers=2,
            requests_per_attacker=4,
            jitter_seconds=2,
            seed=8,
        )

        self.assertEqual(len(requests), 8)
        for attacker in {request.user_id for request in requests}:
            times = sorted(
                request.timestamp for request in requests if request.user_id == attacker
            )
            intervals = [(right - left).total_seconds() for left, right in zip(times, times[1:])]
            self.assertTrue(all(3596 <= interval <= 3604 for interval in intervals))

    def test_generated_requests_are_sorted_and_inside_simulation_period(self):
        start = datetime(2026, 1, 1)
        requests = generate_high_volume_attack(
            self.users,
            duration_hours=1,
            number_of_attackers=5,
            requests_per_attacker=10,
            seed=9,
        )

        timestamps = [request.timestamp for request in requests]
        self.assertEqual(timestamps, sorted(timestamps))
        self.assertTrue(all(start <= timestamp < start + timedelta(hours=1) for timestamp in timestamps))

    def test_invalid_counts_and_timing_options_raise_value_error(self):
        cases = [
            {"number_of_attackers": 1001},
            {"number_of_attackers": -1},
            {"requests_per_attacker": -1},
            {"duration_hours": 0},
            {"timing_pattern": "random"},
            {"burst_duration_fraction": 0},
        ]
        for overrides in cases:
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                params = {
                    "number_of_attackers": 2,
                    "requests_per_attacker": 2,
                    **overrides,
                }
                generate_high_volume_attack(self.users, **params)

    def test_distributed_generator_rejects_more_attackers_than_users(self):
        with self.assertRaisesRegex(ValueError, "exceeds available users"):
            generate_distributed_attack(
                self.users,
                number_of_attackers=len(self.users) + 1,
                requests_per_attacker=1,
            )
