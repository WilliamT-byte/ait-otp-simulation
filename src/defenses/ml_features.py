"""Rolling OTP request counts for training and scoring.

Create one MLFeatureExtractor per simulation run or independent replay.
Pass every attempted OTP request to observe() in timestamp order, keeping
the same tie order when replaying requests with equal timestamps. The returned
counts describe history before that request is added. Use the same extraction
path for training and scoring, and collect labels separately for evaluation
or supervised training.
"""

from __future__ import annotations

from datetime import timedelta
from typing import TYPE_CHECKING

from .rolling_count import RollingCount

if TYPE_CHECKING:
    from ..simulator.traffic import DecisionRequest, OTPRequest


class MLFeatureExtractor:
    """Track recent request volume by IP and device within one replay."""

    def __init__(self) -> None:
        self._ip = RollingCount(timedelta(minutes=5))
        self._device = RollingCount(timedelta(hours=1))

    def observe(self, request: DecisionRequest | OTPRequest) -> dict[str, int]:
        """Return counts for prior requests, then record this request.

        Requests exactly one window old are expired. Earlier requests with
        the same timestamp count in replay order. An out-of-order timestamp
        raises ValueError before history changes. IDs only group events.
        """
        timestamp = request.timestamp
        return {
            "ip_requests_5min": self._ip.observe(timestamp, request.ip_address),
            "device_requests_1h": self._device.observe(timestamp, request.device_id),
        }
