from datetime import datetime, timedelta
from decimal import Decimal
from unittest import TestCase

from src.evaluation.metrics import summarize_rows


START = datetime(2026, 1, 1)


def row(seconds, *, is_attack, allowed, scenario="sample", defense="device_count"):
    return {
        "scenario": scenario,
        "defense": defense,
        "timestamp": START + timedelta(seconds=seconds),
        "is_attack": is_attack,
        "allowed": allowed,
        "sms_cost": 0.0075,
    }


class ReplayMetricsTests(TestCase):
    def test_confusion_counts_and_attack_costs_for_unsorted_rows(self):
        rows = [
            row(4, is_attack=True, allowed=False),
            row(2, is_attack=False, allowed=True),
            row(1, is_attack=False, allowed=False),
            row(0, is_attack=True, allowed=True),
        ]
        undefended = [dict(event, defense="none", allowed=True) for event in rows]
        groups = summarize_rows(iter(rows + undefended))
        metrics = groups["sample", "device_count"]

        self.assertEqual(metrics.true_positives, 1)
        self.assertEqual(metrics.false_positives, 1)
        self.assertEqual(metrics.false_negatives, 1)
        self.assertEqual(metrics.true_negatives, 1)
        self.assertEqual(metrics.precision, 0.5)
        self.assertEqual(metrics.recall, 0.5)
        self.assertEqual(metrics.f1, 0.5)
        self.assertEqual(metrics.false_positive_rate, 0.5)
        self.assertEqual(metrics.first_detection_seconds, 4.0)
        self.assertEqual(metrics.sms_cost, Decimal("0.0150"))
        self.assertEqual(metrics.attack_cost_avoided, Decimal("0.0075"))
        self.assertEqual(metrics.remaining_attack_cost, Decimal("0.0075"))
        self.assertEqual(metrics.legitimate_cost_avoided, Decimal("0.0075"))
        self.assertEqual(metrics.cost_prevented, Decimal("0.0150"))
        self.assertEqual(
            metrics.attack_cost_avoided + metrics.remaining_attack_cost,
            groups["sample", "none"].remaining_attack_cost,
        )

    def test_immediate_block_and_missing_legitimate_traffic(self):
        groups = summarize_rows([
            row(3, is_attack=True, allowed=False),
            row(1, is_attack=True, allowed=False),
        ])
        metrics = groups["sample", "device_count"]

        self.assertEqual(metrics.first_detection_seconds, 0.0)
        self.assertIsNone(metrics.false_positive_rate)

    def test_allowed_attack_has_zero_recall_with_no_first_detection(self):
        groups = summarize_rows([row(0, is_attack=True, allowed=True)])
        metrics = groups["sample", "device_count"]

        self.assertEqual(metrics.recall, 0.0)
        self.assertEqual(metrics.f1, 0.0)
        self.assertIsNone(metrics.precision)
        self.assertIsNone(metrics.first_detection_seconds)
        self.assertEqual(metrics.cost_prevented, Decimal(0))

    def test_legitimate_block_alone_has_no_attack_savings(self):
        groups = summarize_rows([row(0, is_attack=False, allowed=False)])
        metrics = groups["sample", "device_count"]

        self.assertIsNone(metrics.recall)
        self.assertIsNone(metrics.first_detection_seconds)
        self.assertEqual(metrics.false_positive_rate, 1.0)
        self.assertEqual(metrics.attack_cost_avoided, Decimal(0))
        self.assertEqual(metrics.remaining_attack_cost, Decimal(0))
        self.assertEqual(metrics.legitimate_cost_avoided, Decimal("0.0075"))

    def test_same_defense_has_separate_totals_per_scenario(self):
        groups = summarize_rows([
            row(0, is_attack=True, allowed=True, scenario="first"),
            row(0, is_attack=True, allowed=False, scenario="second"),
        ])

        self.assertEqual(groups["first", "device_count"].recall, 0.0)
        self.assertEqual(groups["second", "device_count"].recall, 1.0)
