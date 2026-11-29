from ..simulator.traffic import Decision, DecisionRequest, Defense
from .ml_features import MLFeatureExtractor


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
