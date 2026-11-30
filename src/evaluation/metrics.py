"""Aggregate request-level replay outcomes by scenario and defense."""

from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal


def _fraction(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


@dataclass
class ReplayMetrics:
    """Counts, simulated latency, and unrounded SMS costs for one replay group."""

    true_positives: int = 0
    false_positives: int = 0
    false_negatives: int = 0
    true_negatives: int = 0
    sms_cost: Decimal = Decimal(0)
    attack_cost_avoided: Decimal = Decimal(0)
    remaining_attack_cost: Decimal = Decimal(0)
    legitimate_cost_avoided: Decimal = Decimal(0)
    _first_attack: datetime | None = field(default=None, init=False, repr=False)
    _first_blocked_attack: datetime | None = field(default=None, init=False, repr=False)

    @property
    def precision(self) -> float | None:
        return _fraction(self.true_positives, self.true_positives + self.false_positives)

    @property
    def recall(self) -> float | None:
        return _fraction(self.true_positives, self.true_positives + self.false_negatives)

    @property
    def false_positive_rate(self) -> float | None:
        return _fraction(self.false_positives, self.false_positives + self.true_negatives)

    @property
    def f1(self) -> float | None:
        twice_true_positives = 2 * self.true_positives
        return _fraction(
            twice_true_positives, twice_true_positives + self.false_positives + self.false_negatives
        )

    @property
    def first_detection_seconds(self) -> float | None:
        if self._first_attack is None or self._first_blocked_attack is None:
            return None
        return (self._first_blocked_attack - self._first_attack).total_seconds()

    @property
    def cost_prevented(self) -> Decimal:
        return self.attack_cost_avoided + self.legitimate_cost_avoided

    def _add(self, row: dict) -> None:
        price = Decimal(str(row["sms_cost"]))
        allowed = row["allowed"]
        if allowed:
            self.sms_cost += price

        if row["is_attack"]:
            timestamp = row["timestamp"]
            if self._first_attack is None or timestamp < self._first_attack:
                self._first_attack = timestamp
            if allowed:
                self.false_negatives += 1
                self.remaining_attack_cost += price
            else:
                self.true_positives += 1
                self.attack_cost_avoided += price
                if self._first_blocked_attack is None or timestamp < self._first_blocked_attack:
                    self._first_blocked_attack = timestamp
        elif allowed:
            self.true_negatives += 1
        else:
            self.false_positives += 1
            self.legitimate_cost_avoided += price


def summarize_rows(rows: Iterable[dict]) -> dict[tuple[str, str], ReplayMetrics]:
    """Aggregate in-memory replay rows, with no requirement on row order."""
    groups: dict[tuple[str, str], ReplayMetrics] = {}
    for row in rows:
        key = (row["scenario"], row["defense"])
        metrics = groups.get(key)
        if metrics is None:
            metrics = ReplayMetrics()
            groups[key] = metrics
        metrics._add(row)
    return groups
