"""Deterministic generators for simulated AIT traffic.

All addresses are synthetic RFC1918 IPv4 addresses. These generators only
create in-memory OTPRequest records; they do not send traffic or SMS.
"""

from datetime import datetime, timedelta
from ipaddress import IPv4Address

import numpy as np

from .traffic import OTPRequest
from .users import SimulatedUser

_START_TIME = datetime(2026, 1, 1)
_IP_BASE = int(IPv4Address("10.0.0.0"))
_IP_CAPACITY = 1 << 24  # 10.0.0.0/8


def _validate(
    users: list[SimulatedUser], duration_hours: float, number_of_attackers: int,
    requests_per_attacker: int,
) -> None:
    if duration_hours <= 0:
        raise ValueError("duration_hours must be positive")
    if number_of_attackers < 0:
        raise ValueError("number_of_attackers cannot be negative")
    if number_of_attackers > len(users):
        raise ValueError(
            f"number_of_attackers ({number_of_attackers}) exceeds available users ({len(users)})"
        )
    if number_of_attackers > _IP_CAPACITY:
        raise ValueError(f"number_of_attackers exceeds IPv4 capacity of {_IP_CAPACITY}")
    if requests_per_attacker < 0:
        raise ValueError("requests_per_attacker cannot be negative")


def _generate_attack(
    users: list[SimulatedUser],
    *,
    duration_hours: float,
    number_of_attackers: int,
    requests_per_attacker: int,
    seed: int,
    timing_pattern: str,
    burst_duration_fraction: float = 0.1,
    jitter_seconds: float = 0.0,
) -> list[OTPRequest]:
    _validate(users, duration_hours, number_of_attackers, requests_per_attacker)
    if timing_pattern not in {"uniform", "steady", "burst"}:
        raise ValueError("timing_pattern must be 'uniform', 'steady', or 'burst'")
    if not 0 < burst_duration_fraction <= 1:
        raise ValueError("burst_duration_fraction must be in (0, 1]")
    if jitter_seconds < 0:
        raise ValueError("jitter_seconds cannot be negative")

    rng = np.random.default_rng(seed)
    duration_seconds = duration_hours * 3600
    burst_seconds = duration_seconds * burst_duration_fraction
    requests: list[OTPRequest] = []

    for attacker_index, attacker in enumerate(users[:number_of_attackers]):
        if timing_pattern == "uniform":
            offsets = rng.uniform(0, duration_seconds, requests_per_attacker)
        elif timing_pattern == "burst":
            burst_start = rng.uniform(0, max(0, duration_seconds - burst_seconds))
            offsets = burst_start + rng.uniform(0, burst_seconds, requests_per_attacker)
        else:
            # Even spacing avoids accidental clumps; optional bounded jitter
            # keeps the pattern from being perfectly periodic.
            spacing = duration_seconds / max(requests_per_attacker, 1)
            offsets = (np.arange(requests_per_attacker) + 0.5) * spacing
            if jitter_seconds:
                offsets += rng.uniform(-jitter_seconds, jitter_seconds, requests_per_attacker)
            offsets = np.clip(offsets, 0, np.nextafter(duration_seconds, 0))

        source_ip = str(IPv4Address(_IP_BASE + attacker_index))
        for request_index, offset in enumerate(offsets):
            request_time = _START_TIME + timedelta(seconds=float(offset))
            requests.append(OTPRequest(
                timestamp=request_time,
                user_id=f"attacker_{attacker_index + 1:06d}",
                device_id=f"attack_device_{attacker_index + 1:06d}",
                ip_address=source_ip,
                destination_id=f"attack_destination_{attacker_index + 1:06d}_{request_index:06d}",
                ip_country=attacker.country,
                destination_country=attacker.country,
                verified=False,
                is_attack=True,
            ))

    requests.sort(key=lambda request: request.timestamp)
    return requests


def generate_high_volume_attack(
    users: list[SimulatedUser],
    duration_hours: float = 24,
    number_of_attackers: int = 10,
    requests_per_attacker: int = 1000,
    seed: int = 42,
    timing_pattern: str = "uniform",
    burst_duration_fraction: float = 0.1,
) -> list[OTPRequest]:
    """Generate high-volume AIT from a configurable number of sources.

    ``timing_pattern`` can be ``uniform``, ``steady``, or ``burst``. Intensity
    is controlled by attacker count and requests per attacker.
    """
    return _generate_attack(
        users, duration_hours=duration_hours, number_of_attackers=number_of_attackers,
        requests_per_attacker=requests_per_attacker, seed=seed,
        timing_pattern=timing_pattern, burst_duration_fraction=burst_duration_fraction,
    )


def generate_distributed_attack(
    users: list[SimulatedUser],
    duration_hours: float = 24,
    number_of_attackers: int = 1000,
    requests_per_attacker: int = 10,
    seed: int = 42,
    timing_pattern: str = "uniform",
) -> list[OTPRequest]:
    """Generate AIT spread across many independent simulated sources."""
    return _generate_attack(
        users, duration_hours=duration_hours, number_of_attackers=number_of_attackers,
        requests_per_attacker=requests_per_attacker, seed=seed,
        timing_pattern=timing_pattern,
    )


def generate_low_and_slow_attack(
    users: list[SimulatedUser],
    duration_hours: float = 24,
    number_of_attackers: int = 100,
    requests_per_attacker: int = 24,
    seed: int = 42,
    jitter_seconds: float = 0,
) -> list[OTPRequest]:
    """Generate low-rate requests at steady intervals from each source.

    Defaults to one request per attacker per hour over a 24-hour run. Set
    ``requests_per_attacker`` and ``jitter_seconds`` to tune the rate/pattern.
    """
    return _generate_attack(
        users, duration_hours=duration_hours, number_of_attackers=number_of_attackers,
        requests_per_attacker=requests_per_attacker, seed=seed,
        timing_pattern="steady", jitter_seconds=jitter_seconds,
    )


if __name__ == "__main__":
    from .users import generate_simulated_users

    simulated_users = generate_simulated_users(number_of_users=1000, seed=42)
    generated = generate_high_volume_attack(simulated_users, seed=42)
    print(f"Attack requests: {len(generated)}")
    for request in generated[:10]:
        print(request)
