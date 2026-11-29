"""Train and compare OTP detectors on scenario-independent request streams."""

from collections.abc import Iterable
from dataclasses import dataclass
from math import isfinite

import numpy as np
from numpy.typing import ArrayLike
from sklearn.metrics import confusion_matrix, roc_curve

from src.defenses.ml import MLDetector
from src.defenses.ml_features import MLFeatureExtractor
from src.simulator.traffic import OTPRequest


@dataclass(frozen=True)
class Evaluation:
    threshold: float
    true_negatives: int
    false_positives: int
    false_negatives: int
    true_positives: int

    @property
    def precision(self) -> float:
        flagged = self.true_positives + self.false_positives
        return self.true_positives / flagged if flagged else 0.0

    @property
    def recall(self) -> float:
        return self.true_positives / (self.true_positives + self.false_negatives)

    @property
    def false_positive_rate(self) -> float:
        return self.false_positives / (self.false_positives + self.true_negatives)


@dataclass(frozen=True)
class ExperimentResult:
    split_sizes: tuple[int, int, int]
    random_forest: Evaluation
    device_rule: Evaluation


@dataclass(frozen=True)
class Calibration:
    """A fitted model and cutoffs selected on an independent validation run."""

    model: MLDetector
    forest_threshold: float
    device_threshold: float
    split_sizes: tuple[int, int]


def _extract(
    requests: Iterable[OTPRequest], split: str,
) -> tuple[list[dict[str, int]], list[bool]]:
    extractor = MLFeatureExtractor()
    features, labels = [], []
    for request in sorted(requests, key=lambda request: request.timestamp):
        features.append(extractor.observe(request))
        labels.append(request.is_attack)
    if set(labels) != {False, True}:
        raise ValueError(f"{split}: provide both legitimate and attack requests")
    return features, labels


def choose_threshold(labels: ArrayLike, scores: ArrayLike, max_fpr: float) -> float:
    """Maximize validation recall under the false-positive budget."""
    if not isfinite(max_fpr) or not 0 <= max_fpr <= 1:
        raise ValueError("False-positive budget must be between 0 and 1")
    fpr, recall, thresholds = roc_curve(labels, scores, drop_intermediate=False)
    allowed = fpr <= max_fpr
    # ROC thresholds descend, so equal recall favors the stricter threshold.
    return float(thresholds[allowed][np.argmax(recall[allowed])])


def fit_comparison(
    *,
    train: Iterable[OTPRequest],
    validation: Iterable[OTPRequest],
    max_validation_fpr: float = 0.01,
    model_seed: int = 42,
) -> Calibration:
    """Fit once and select both cutoffs at the same validation FPR budget."""
    train_rows, train_labels = _extract(train, "train")
    validation_rows, validation_labels = _extract(validation, "validation")

    model = MLDetector(seed=model_seed)
    model.fit(train_rows, train_labels)
    return Calibration(
        model=model,
        forest_threshold=choose_threshold(
            validation_labels, model.score(validation_rows), max_validation_fpr
        ),
        device_threshold=choose_threshold(
            validation_labels, [row["device_requests_1h"] for row in validation_rows],
            max_validation_fpr,
        ),
        split_sizes=(len(train_rows), len(validation_rows)),
    )


def _evaluate(test_labels: list[bool], test_scores: ArrayLike, threshold: float) -> Evaluation:
    predicted = np.asarray(test_scores) >= threshold
    tn, fp, fn, tp = confusion_matrix(
        test_labels, predicted, labels=[False, True]
    ).ravel()
    return Evaluation(threshold, int(tn), int(fp), int(fn), int(tp))


def run_experiment(
    *,
    train: Iterable[OTPRequest],
    validation: Iterable[OTPRequest],
    test: Iterable[OTPRequest],
    max_validation_fpr: float = 0.01,
    model_seed: int = 42,
) -> ExperimentResult:
    """Fit on train, select thresholds on validation, and report on test.

    Pass independent synthetic runs, each containing both labels. A split
    may use a different scenario from the other splits. Requests are sorted
    by timestamp, preserving input order for ties. Each split starts with
    fresh feature history and both detectors see the same features.
    """
    calibration = fit_comparison(
        train=train, validation=validation,
        max_validation_fpr=max_validation_fpr, model_seed=model_seed,
    )
    test_rows, test_labels = _extract(test, "test")
    forest = _evaluate(
        test_labels, calibration.model.score(test_rows), calibration.forest_threshold,
    )
    device_rule = _evaluate(
        test_labels, [row["device_requests_1h"] for row in test_rows], calibration.device_threshold,
    )
    return ExperimentResult((*calibration.split_sizes, len(test_rows)), forest, device_rule)
