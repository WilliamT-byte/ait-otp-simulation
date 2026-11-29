from datetime import datetime, timedelta
from unittest import TestCase

from src.simulator.traffic import OTPRequest, SMSGateway, merge


def request(seconds, user="u", country="US", is_attack=False):
    return OTPRequest(
        timestamp=datetime(2026, 1, 1) + timedelta(seconds=seconds),
        user_id=user,
        device_id="d",
        ip_address="192.0.2.1",
        ip_country="US",
        destination_id="dest",
        destination_country=country,
        verified=not is_attack,
        is_attack=is_attack,
    )


class MergeTests(TestCase):
    def test_sorts_assigns_ids_and_keeps_stream_order_on_ties(self):
        legit = [request(5, "legit_late"), request(1, "legit_tie")]
        attack = [request(1, "attack_tie", is_attack=True), request(0, "attack_first", is_attack=True)]

        merged = merge(legit, attack)

        self.assertEqual(
            [r.user_id for r in merged],
            ["attack_first", "legit_tie", "attack_tie", "legit_late"],
        )
        self.assertEqual([r.request_id for r in merged], [0, 1, 2, 3])
        self.assertEqual(legit[0].request_id, -1)  # inputs untouched


class SMSGatewayTests(TestCase):
    def test_charges_destination_country_with_default_fallback(self):
        gateway = SMSGateway({"US": 0.01, "LV": 0.25}, default_cost=0.05)

        costs = [gateway.send(request(0, country=c)) for c in ("US", "LV", "ZZ")]

        self.assertEqual(costs, [0.01, 0.25, 0.05])
        self.assertAlmostEqual(gateway.total_cost, 0.31)
        self.assertEqual(gateway.sent, 3)
