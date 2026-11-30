from collections.abc import Mapping
from dataclasses import dataclass
from datetime import timedelta
from typing import Self

from ..simulator.traffic import Decision, DecisionRequest, Defense
from .ml_features import MLFeatureExtractor
from .rolling_count import RollingCount


_KEY_FIELDS = {
    "ip": "ip_address",
    "account": "user_id",
    "device": "device_id",
    "destination": "destination_id",
}
_MAX_WINDOW_SECONDS = timedelta.max // timedelta(seconds=1)


class NoDefense(Defense):
    """Allows everything. The cost baseline every other defense is compared to."""

    name = "none"

    def decide(self, req: DecisionRequest) -> Decision:
        return Decision(allow=True)


class DeviceCountDefense(Defense):
    """Rate limit devices using all attempts during the past hour."""

    name = "device_count"

    def __init__(self, threshold: float = 2) -> None:
        self._threshold = threshold
        self._features = MLFeatureExtractor()

    def decide(self, req: DecisionRequest) -> Decision:
        count = self._features.observe(req)["device_requests_1h"]
        if count >= self._threshold:
            return Decision(allow=False, score=count, reason="device_requests_1h")
        return Decision(allow=True, score=count)


@dataclass(frozen=True)
class Limit:
    threshold: int
    window_seconds: int

    def __post_init__(self) -> None:
        if type(self.threshold) is not int or self.threshold < 1:
            raise ValueError("threshold must be a positive integer")
        if type(self.window_seconds) is not int or not 1 <= self.window_seconds <= _MAX_WINDOW_SECONDS:
            raise ValueError(f"window_seconds must be an integer from 1 to {_MAX_WINDOW_SECONDS}")


class RateLimitDefense(Defense):
    """Apply independent rolling limits by IP, account, device, or destination."""

    name = "rate_limit"

    def __init__(self, limits: Mapping[str, Limit], *, cutoff: float = 1.0) -> None:
        if not limits:
            raise ValueError("rate_limit.limits must contain at least one limit")
        for key in limits:
            if key not in _KEY_FIELDS:
                raise ValueError(f"Unknown rate_limit key {key!r}; choose from {list(_KEY_FIELDS)}")
        if type(cutoff) not in (int, float) or not cutoff >= 0:
            raise ValueError("rate_limit cutoff must be nonnegative")

        self._cutoff = cutoff
        self._limits = {
            key: (limits[key].threshold, RollingCount(timedelta(seconds=limits[key].window_seconds)))
            for key in _KEY_FIELDS
            if key in limits
        }

    @classmethod
    def from_config(cls, config: object, *, cutoff: float = 1.0) -> Self:
        if not isinstance(config, Mapping) or config.keys() != {"limits"}:
            raise ValueError("rate_limit configuration must contain a rate_limit.limits mapping")
        options = config["limits"]
        if not isinstance(options, Mapping):
            raise ValueError("rate_limit.limits must be a mapping")

        limits = {}
        for key, settings in options.items():
            if not isinstance(settings, Mapping) or settings.keys() != {"threshold", "window_seconds"}:
                raise ValueError(f"rate_limit.limits.{key} must define threshold and window_seconds")
            try:
                limits[key] = Limit(settings["threshold"], settings["window_seconds"])
            except ValueError as error:
                raise ValueError(f"rate_limit.limits.{key}: {error}") from error
        return cls(limits, cutoff=cutoff)

    def decide(self, req: DecisionRequest) -> Decision:
        # Read and update every counter before picking the strongest signal.
        scores = {
            key: counter.observe(req.timestamp, getattr(req, _KEY_FIELDS[key])) / threshold
            for key, (threshold, counter) in self._limits.items()
        }
        key = max(scores, key=scores.__getitem__)
        score = scores[key]
        if score >= self._cutoff:
            return Decision(allow=False, score=score, reason=f"rate_limit:{key}")
        return Decision(allow=True, score=score)
