from datetime import datetime, timedelta
from unittest import TestCase

from experiments.ml_pipeline import choose_threshold, run_experiment
from src.defenses.ml import MLDetector
from src.simulator.traffic import OTPRequest


def traffic(attack_count):
    start = datetime(2026, 1, 1)
    for second in range(attack_count + 1):
        is_attack = second != 0
        yield OTPRequest(
            timestamp=start + timedelta(seconds=second),
            user_id="account",
            device_id="device",
            ip_address="192.0.2.1",
            ip_country="US",
            destination_id="destination",
            destination_country="US",
            verified=not is_attack,
            is_attack=is_attack,
        )


class MLTrainingTests(TestCase):
    def test_threshold_respects_false_positive_budget_with_tied_scores(self):
        labels = [False, False, True, True, True]
        scores = [0.1, 0.5, 0.5, 0.8, 0.9]

        self.assertEqual(choose_threshold(labels, scores, max_fpr=0.0), 0.8)
        self.assertEqual(choose_threshold(labels, scores, max_fpr=0.5), 0.5)

    def test_detector_scores_behavior_and_ignores_extra_fields(self):
        quiet = {"ip_requests_5min": 0, "device_requests_1h": 0}
        busy = {"ip_requests_5min": 5, "device_requests_1h": 40}
        detector = MLDetector(seed=42)
        detector.fit([quiet, busy] * 10, [False, True] * 10)

        quiet_score, busy_score, extra_fields_score = detector.score(
            [quiet, busy, {**quiet, "is_attack": True, "device_id": "attacker_1"}]
        )

        self.assertLess(quiet_score, busy_score)
        self.assertEqual(quiet_score, extra_fields_score)

    def test_runs_custom_traffic_with_fresh_history_for_each_split(self):
        result = run_experiment(
            train=traffic(4),
            validation=traffic(3),
            test=reversed(list(traffic(2))),
            max_validation_fpr=0,
        )

        self.assertEqual(result.split_sizes, (5, 4, 3))
        self.assertEqual(result.device_rule.threshold, 1)
        for evaluation in (result.random_forest, result.device_rule):
            self.assertEqual(evaluation.false_positives, 0)
            self.assertEqual(evaluation.true_positives, 2)
