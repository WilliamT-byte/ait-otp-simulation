"""Count prior attempts for a key within a rolling time window."""

from collections import Counter, deque
from datetime import datetime, timedelta


class RollingCount:
    def __init__(self, window: timedelta) -> None:
        self._window = window
        self._events: deque[tuple[datetime, str]] = deque()
        self._counts: Counter[str] = Counter()

    def observe(self, timestamp: datetime, key: str) -> int:
        """Read the prior count, then record the current attempt."""
        if self._events and timestamp < self._events[-1][0]:
            raise ValueError("OTP requests must be observed in timestamp order")

        while self._events and timestamp - self._events[0][0] >= self._window:
            _, expired_key = self._events.popleft()
            self._counts[expired_key] -= 1
            if self._counts[expired_key] == 0:
                del self._counts[expired_key]

        prior_count = self._counts[key]
        self._events.append((timestamp, key))
        self._counts[key] += 1
        return prior_count
