from datetime import datetime, timedelta
from unittest import TestCase

from experiments.ml_pipeline import choose_threshold, run_experiment
from src.defenses.ml import FEATURE_NAMES, MLDefense, MLDetector
from src.simulator.traffic import DecisionRequest, OTPRequest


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

    def test_configured_feature_order_drives_detector_and_cache(self):
        class FeatureExtractor:
            def observe(self, request):
                return {"first": request.timestamp.second, "second": 0}

        requests = list(traffic(1))
        defense = MLDefense.train(
            requests,
            feature_names=["second", "first"],
            feature_extractor_factory=FeatureExtractor,
            name="custom",
        )

        self.assertEqual(defense.name, "custom")
        self.assertEqual(defense.detector.feature_names, ("second", "first"))
        self.assertEqual(
            defense.detector._matrix([{"first": 7, "second": 3}]).tolist(),
            [[3, 7]],
        )
        quiet, busy = [defense.decide(req.for_decision()) for req in requests]
        self.assertLess(quiet.score, busy.score)
        self.assertEqual(set(defense._scores), {(0, 0), (0, 1)})

    def test_training_and_replay_extractors_receive_decisions_with_fresh_history(self):
        histories = []

        class FeatureExtractor:
            def __init__(self):
                self.history = []
                histories.append(self.history)

            def observe(self, request):
                count = len(self.history)
                self.history.append(request)
                return {"count": count}

        requests = list(traffic(1))
        defense = MLDefense.train(
            requests,
            feature_names=("count",),
            feature_extractor_factory=FeatureExtractor,
        )
        replay = MLDefense(defense.detector, feature_extractor_factory=FeatureExtractor)
        first = requests[0].for_decision()

        self.assertEqual(defense.decide(first), replay.decide(first))
        self.assertEqual(
            histories, [[req.for_decision() for req in requests], [first], [first]]
        )
        for history in histories:
            for request in history:
                self.assertIs(type(request), DecisionRequest)
                self.assertFalse(hasattr(request, "is_attack"))
                self.assertFalse(hasattr(request, "verified"))

    def test_detector_with_legacy_state_uses_default_features(self):
        quiet = dict.fromkeys(FEATURE_NAMES, 0)
        busy = dict.fromkeys(FEATURE_NAMES, 5)
        detector = MLDetector()
        detector.fit([quiet, busy], [False, True])
        legacy = MLDetector.__new__(MLDetector)
        legacy.__dict__["_model"] = detector._model

        self.assertEqual(legacy.feature_names, FEATURE_NAMES)
        self.assertEqual(
            legacy.score([quiet, busy]).tolist(), detector.score([quiet, busy]).tolist()
        )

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
