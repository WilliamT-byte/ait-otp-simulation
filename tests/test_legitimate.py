from datetime import datetime, timedelta
from unittest import TestCase

from src.simulator.legitimate import generate_realistic_legitimate_traffic
from src.simulator.users import SimulatedUser, generate_realistic_users

START = datetime(2026, 1, 1)


def us_users(n):
    return [
        SimulatedUser(f"user_{i}", f"device_{i}", "192.0.2.1", f"dest_{i}", "US")
        for i in range(n)
    ]


class LegitimateTrafficTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.users = generate_realistic_users(500, seed=3)

    def test_same_seed_is_reproducible(self):
        self.assertEqual(
            generate_realistic_legitimate_traffic(self.users, seed=5),
            generate_realistic_legitimate_traffic(self.users, seed=5),
        )

    def test_requests_are_legitimate_sorted_and_inside_the_period(self):
        requests = generate_realistic_legitimate_traffic(self.users, duration_hours=6, seed=1)
        self.assertTrue(requests)
        self.assertFalse(any(r.is_attack for r in requests))
        times = [r.timestamp for r in requests]
        self.assertEqual(times, sorted(times))
        self.assertTrue(all(START <= t < START + timedelta(hours=6) for t in times))

    def test_busy_hours_beat_the_middle_of_the_night(self):
        # US users are UTC-6, so local hour = UTC hour - 6.
        requests = generate_realistic_legitimate_traffic(us_users(2000), seed=2, verify_probability=1)
        local_hours = [(r.timestamp.hour - 6) % 24 for r in requests]
        night = sum(h < 5 for h in local_hours)
        evening = sum(18 <= h < 23 for h in local_hours)
        self.assertGreater(evening, 3 * night)

    def test_failed_verifications_lead_to_retries(self):
        kwargs = dict(seed=4, verify_probability=0.0, max_attempts=3)
        no_retry = generate_realistic_legitimate_traffic(self.users, retry_probability=0.0, **kwargs)
        always_retry = generate_realistic_legitimate_traffic(self.users, retry_probability=1.0, **kwargs)

        self.assertFalse(any(r.verified for r in always_retry))
        self.assertGreater(len(always_retry), len(no_retry))
        self.assertLessEqual(len(always_retry), 3 * len(no_retry))
        # Same sessions: every first attempt still appears.
        for request in no_retry:
            self.assertIn(request, always_retry)

    def test_always_verified_means_one_request_per_session(self):
        no_retry = generate_realistic_legitimate_traffic(
            self.users, seed=4, verify_probability=0.0, retry_probability=0.0
        )
        verified = generate_realistic_legitimate_traffic(self.users, seed=4, verify_probability=1.0)
        self.assertEqual(len(verified), len(no_retry))
        self.assertTrue(all(r.verified for r in verified))

    def test_second_devices_are_used(self):
        users = generate_realistic_users(200, seed=6, two_device_fraction=1.0)
        self.assertTrue(all(len(u.devices) == 2 for u in users))
        requests = generate_realistic_legitimate_traffic(users, seed=6)
        self.assertTrue(any(r.device_id.endswith("_b") for r in requests))

        single = generate_realistic_users(200, seed=6, two_device_fraction=0.0)
        self.assertTrue(all(u.devices == (u.device_id,) for u in single))

    def test_invalid_settings_raise(self):
        for key, value in [
            ("verify_probability", 1.5),
            ("max_attempts", 0),
            ("max_attempts", 2.5),
            ("max_attempts", True),
            ("duration_hours", 0),
            ("busy_hours", "false"),
            ("mean_retry_delay_seconds", -1),
        ]:
            with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, key):
                generate_realistic_legitimate_traffic([], **{key: value})
