"""Random Forest scoring for the two rolling counts in ml_features.py.

Fit on feature rows and separate boolean labels (True means AIT), then use
score() on rows from a fresh replay. The caller owns the feature extractor
and sets the decision threshold. Scores are estimates from synthetic data.
"""

from collections.abc import Iterable, Mapping, Sequence

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from ..simulator.traffic import Decision, DecisionRequest, Defense, OTPRequest
from .ml_features import MLFeatureExtractor

FEATURE_NAMES = ("ip_requests_5min", "device_requests_1h")


class MLDetector:
    def __init__(self, seed: int = 42) -> None:
        self._model = RandomForestClassifier(
            n_estimators=100, random_state=seed
        )

    def fit(
        self, features: Sequence[Mapping[str, int]], labels: Sequence[bool]
    ) -> None:
        if set(labels) != {False, True}:
            raise ValueError("Training requires both legitimate and AIT requests")
        self._model.fit(self._matrix(features), labels)

    def score(self, features: Sequence[Mapping[str, int]]) -> np.ndarray:
        """Return one AIT score per feature row, in input order."""
        return self._model.predict_proba(self._matrix(features))[:, 1]

    @staticmethod
    def _matrix(features: Sequence[Mapping[str, int]]) -> np.ndarray:
        return np.array([[row[name] for name in FEATURE_NAMES] for row in features])


class MLDefense(Defense):
    """Online wrapper so the simulation runner can use a trained MLDetector."""

    name = "ml"

    def __init__(self, detector: MLDetector, threshold: float = 0.5) -> None:
        self.detector = detector
        self.threshold = threshold
        self.features = MLFeatureExtractor()
        # ponytail: memo by feature values; one predict_proba call is ~ms, so
        # scoring 30k requests individually would take minutes. Features are
        # small integer counts, so only a few hundred distinct rows occur.
        self._scores: dict[tuple, float] = {}

    @classmethod
    def train(
        cls, requests: Iterable[OTPRequest], threshold: float = 0.5, seed: int = 42
    ) -> "MLDefense":
        """Fit on an independent, chronologically ordered training run."""
        extractor = MLFeatureExtractor()
        rows, labels = [], []
        for req in requests:
            rows.append(extractor.observe(req))
            labels.append(req.is_attack)
        detector = MLDetector(seed)
        detector.fit(rows, labels)
        return cls(detector, threshold)

    def decide(self, req: DecisionRequest) -> Decision:
        row = self.features.observe(req)
        key = tuple(row[name] for name in FEATURE_NAMES)
        if key not in self._scores:
            self._scores[key] = float(self.detector.score([row])[0])
        score = self._scores[key]
        if score < self.threshold:
            return Decision(True, score)
        return Decision(False, score, f"ml_score>={self.threshold}")
