"""Rule-based risk scoring over prior-request counts from features.py.

Each enabled rule measures how many prior requests share one value of the
current request (same IP, device, account, destination, or destination
country, or cross-border requests from the same IP) within its own window.
It contributes

    weight * min(prior_count / threshold, 1)

so a rule ramps up linearly and is capped at its weight once the count
reaches its threshold. The risk score is the sum over rules, and a request is
blocked when the score is at or above the cutoff. Because each rule is capped,
a rule whose weight is below the cutoff (for example a busy shared
destination) cannot block a request on its own.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import timedelta
from typing import Self

from ..simulator.traffic import Decision, DecisionRequest, Defense
from .baseline import Limit
from .features import SIGNALS, RequestHistory


@dataclass(frozen=True)
class Rule(Limit):
    """A Limit (threshold, window_seconds) plus how much it adds to the score."""

    weight: float

    def __post_init__(self) -> None:
        super().__post_init__()
        if type(self.weight) not in (int, float) or not 0 <= self.weight < math.inf:
            raise ValueError("weight must be a finite nonnegative number")


class RiskRulesDefense(Defense):
    """Block when the weighted sum of rule signals reaches the cutoff."""

    name = "risk_rules"

    def __init__(self, rules: Mapping[str, Rule], *, cutoff: float = 1.0) -> None:
        if not rules:
            raise ValueError("risk_rules.rules must contain at least one rule")
        if type(cutoff) not in (int, float) or not cutoff >= 0:
            raise ValueError("risk_rules.cutoff must be nonnegative")

        self._cutoff = cutoff
        # Fixed signal order makes ties for the top contributor deterministic.
        self._rules = {signal: rules[signal] for signal in SIGNALS if signal in rules}
        # RequestHistory rejects unknown signal names.
        self._history = RequestHistory(
            {signal: timedelta(seconds=rule.window_seconds) for signal, rule in rules.items()}
        )

    @classmethod
    def from_config(cls, config: object, *, cutoff: float | None = None) -> Self:
        """Build from the risk_rules mapping. A cutoff passed here (e.g. one
        calibrated on validation traffic) overrides risk_rules.cutoff."""
        if not isinstance(config, Mapping) or "rules" not in config or not config.keys() <= {"rules", "cutoff"}:
            raise ValueError("risk_rules configuration must contain risk_rules.rules and optionally risk_rules.cutoff")
        options = config["rules"]
        if not isinstance(options, Mapping):
            raise ValueError("risk_rules.rules must be a mapping")

        rules = {}
        for signal, settings in options.items():
            if not isinstance(settings, Mapping) or settings.keys() != {"threshold", "window_seconds", "weight"}:
                raise ValueError(f"risk_rules.rules.{signal} must define threshold, window_seconds, and weight")
            try:
                rules[signal] = Rule(settings["threshold"], settings["window_seconds"], settings["weight"])
            except ValueError as error:
                raise ValueError(f"risk_rules.rules.{signal}: {error}") from error
        if cutoff is None:
            cutoff = config.get("cutoff", 1.0)
        return cls(rules, cutoff=cutoff)

    def contributions(self, counts: Mapping[str, int]) -> dict[str, float]:
        """Score added by each rule for the given prior counts."""
        return {
            signal: rule.weight * min(counts[signal] / rule.threshold, 1.0)
            for signal, rule in self._rules.items()
        }

    def decide(self, req: DecisionRequest) -> Decision:
        contributions = self.contributions(self._history.observe(req))
        # Round away float noise so e.g. 0.1 + 0.2 + 0.7 meets a 1.0 cutoff.
        score = round(math.fsum(contributions.values()), 9)
        if score >= self._cutoff:
            top = max(contributions, key=contributions.__getitem__)
            return Decision(allow=False, score=score, reason=f"risk_rules:{top}")
        return Decision(allow=True, score=score)
