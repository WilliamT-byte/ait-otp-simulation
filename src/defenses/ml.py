"""Random Forest scoring for the two rolling counts in ml_features.py.

Fit on feature rows and separate boolean labels (True means AIT), then use
score() on rows from a fresh replay. The caller owns the feature extractor
and sets the decision threshold. Scores are estimates from synthetic data.
"""

from collections.abc import Mapping, Sequence

import numpy as np
from sklearn.ensemble import RandomForestClassifier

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
