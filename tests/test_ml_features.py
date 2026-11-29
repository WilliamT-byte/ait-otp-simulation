from datetime import datetime, timedelta
from unittest import TestCase

from src.defenses.ml_features import MLFeatureExtractor
from src.simulator.traffic import OTPRequest


def request(seconds, ip="ip-a", device="device-a", is_attack=False):
    return OTPRequest(
        timestamp=datetime(2026, 1, 1) + timedelta(seconds=seconds),
        user_id="user",
        device_id=device,
        ip_address=ip,
        ip_country="US",
        destination_id="destination",
        destination_country="US",
        verified=not is_attack,
        is_attack=is_attack,
    )


class MLFeatureTests(TestCase):
    def test_counts_prior_requests_by_ip_and_device(self):
        extractor = MLFeatureExtractor()
        requests = [
            request(0),
            request(0, device="device-b", is_attack=True),
            request(1, ip="ip-b"),
            request(299),
            request(300),
            request(3600),
        ]
        expected = [(0, 0), (1, 0), (0, 1), (2, 2), (1, 3), (0, 3)]

        for event, (ip_count, device_count) in zip(requests, expected):
            with self.subTest(event=event):
                self.assertEqual(
                    extractor.observe(event),
                    {
                        "ip_requests_5min": ip_count,
                        "device_requests_1h": device_count,
                    },
                )

    def test_rejects_out_of_order_requests_without_updating_history(self):
        extractor = MLFeatureExtractor()
        extractor.observe(request(10))

        with self.assertRaises(ValueError):
            extractor.observe(request(9))

        self.assertEqual(
            extractor.observe(request(11)),
            {"ip_requests_5min": 1, "device_requests_1h": 1},
        )
