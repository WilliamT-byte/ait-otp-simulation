"""Rolling prior-request counts for the rule-based risk detector.

Create one RequestHistory per simulation run or independent replay and pass
every attempted OTP request (allowed or blocked) to observe() in timestamp
order. Each count describes requests seen before the current one, so only
information available before the SMS is sent is used. Labels and
verification outcomes are never read.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import timedelta
from typing import TYPE_CHECKING

from .rolling_count import RollingCount

if TYPE_CHECKING:
    from ..simulator.traffic import DecisionRequest

# Signal name -> request field whose value groups prior requests.
SIGNAL_FIELDS = {
    "ip": "ip_address",
    "device": "device_id",
    "account": "user_id",
    "destination": "destination_id",
    "destination_country": "destination_country",
}
# Prior cross-border requests (ip_country != destination_country) from the
# same IP. Zero whenever the current request stays within one country.
GEO_SIGNAL = "geo_mismatch"
SIGNALS = (*SIGNAL_FIELDS, GEO_SIGNAL)


class RequestHistory:
    """Count prior requests per signal, each within its own rolling window."""

    def __init__(self, windows: Mapping[str, timedelta]) -> None:
        for signal in windows:
            if signal not in SIGNALS:
                raise ValueError(f"Unknown signal {signal!r}; choose from {list(SIGNALS)}")
        # Fixed signal order keeps output (and tie-breaking downstream) stable.
        self._counters = {
            signal: RollingCount(windows[signal]) for signal in SIGNALS if signal in windows
        }

    def observe(self, request: DecisionRequest) -> dict[str, int]:
        """Return prior counts per signal, then record this request.

        Requests exactly one window old are expired. An out-of-order
        timestamp raises ValueError before any history changes.
        """
        counts = {}
        for signal, counter in self._counters.items():
            if signal == GEO_SIGNAL:
                cross_border = request.ip_country != request.destination_country
                # Same-country requests go under a shared None key: they keep the
                # window's time order checked but never count toward an IP.
                prior = counter.observe(request.timestamp, request.ip_address if cross_border else None)
                counts[signal] = prior if cross_border else 0
            else:
                counts[signal] = counter.observe(request.timestamp, getattr(request, SIGNAL_FIELDS[signal]))
        return counts
