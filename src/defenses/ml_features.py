"""Rolling OTP request counts for training and scoring.

Create one MLFeatureExtractor per simulation run or independent replay.
Pass every attempted OTP request to observe() in timestamp order, keeping
the same tie order when replaying requests with equal timestamps. The returned
counts describe history before that request is added. Use the same extraction
path for training and scoring, and collect labels separately for evaluation
or supervised training.
"""

from __future__ import annotations

from collections import Counter, deque
from datetime import datetime, timedelta
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..simulator.traffic import DecisionRequest, OTPRequest


class _RollingCount:
    def __init__(self, window: timedelta) -> None:
        self.window = window
        self.events: deque[tuple[datetime, str]] = deque()
        self.counts: Counter[str] = Counter()

    def observe(self, timestamp: datetime, key: str) -> int:
        cutoff = timestamp - self.window
        while self.events and self.events[0][0] <= cutoff:
            _, expired_key = self.events.popleft()
            self.counts[expired_key] -= 1
            if self.counts[expired_key] == 0:
                del self.counts[expired_key]

        prior_count = self.counts[key]
        self.events.append((timestamp, key))
        self.counts[key] += 1
        return prior_count


class MLFeatureExtractor:
    """Track recent request volume by IP and device within one replay."""

    def __init__(self) -> None:
        self._ip = _RollingCount(timedelta(minutes=5))
        self._device = _RollingCount(timedelta(hours=1))
        self._last_timestamp: datetime | None = None

    def observe(self, request: DecisionRequest | OTPRequest) -> dict[str, int]:
        """Return counts for prior requests, then record this request.

        Requests exactly one window old are expired. Earlier requests with
        the same timestamp count in replay order. An out-of-order timestamp
        raises ValueError before history changes. IDs only group events.
        """
        timestamp = request.timestamp
        if self._last_timestamp is not None and timestamp < self._last_timestamp:
            raise ValueError("OTP requests must be observed in timestamp order")

        self._last_timestamp = timestamp
        return {
            "ip_requests_5min": self._ip.observe(timestamp, request.ip_address),
            "device_requests_1h": self._device.observe(timestamp, request.device_id),
        }
