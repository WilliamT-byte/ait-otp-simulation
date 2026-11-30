from datetime import datetime, timedelta
from math import isfinite

import numpy as np

from .traffic import OTPRequest
from .users import UTC_OFFSET_HOURS, SimulatedUser, generate_realistic_users

START_TIME = datetime(2026, 1, 1)

# Relative login activity for each local hour 0..23.
HOURLY_ACTIVITY = np.array([
    0.20, 0.12, 0.08, 0.06, 0.06, 0.10,  # 00-05 night
    0.30, 0.60, 0.90, 1.10, 1.20, 1.20,  # 06-11 morning ramp
    1.15, 1.10, 1.05, 1.00, 1.00, 1.05,  # 12-17 afternoon
    1.15, 1.30, 1.35, 1.20, 0.80, 0.45,  # 18-23 evening peak
])

RETRY_MIN_DELAY_SECONDS = 30  # "resend code" is usually disabled for ~30 s


def generate_legitimate_traffic(
    users: list[SimulatedUser],
    duration_hours: int = 24,
    average_requests_per_user: float = 2.0,
    seed: int = 42,
) -> list[OTPRequest]:
    """Generate the original uniform, always-verified traffic for legacy replays."""
    rng = np.random.default_rng(seed)
    total_seconds = duration_hours * 60 * 60
    requests = []

    for user in users:
        for _ in range(rng.poisson(average_requests_per_user)):
            offset = int(rng.integers(0, total_seconds))
            requests.append(OTPRequest(
                timestamp=START_TIME + timedelta(seconds=offset),
                user_id=user.user_id,
                device_id=user.device_id,
                ip_address=user.ip_address,
                ip_country=user.country,
                destination_id=user.destination_id,
                destination_country=user.country,
                verified=True,
                is_attack=False,
            ))

    requests.sort(key=lambda request: request.timestamp)
    return requests


def _session_start_times(
    rng: np.random.Generator, count: int, utc_offset: float, total_seconds: float
) -> np.ndarray:
    peak = HOURLY_ACTIVITY.max()
    accepted = np.empty(0)
    while accepted.size < count:
        candidates = rng.uniform(0, total_seconds, size=4 * count)
        local_hour = ((candidates / 3600 + utc_offset) % 24).astype(int) % 24
        keep = rng.random(candidates.size) < HOURLY_ACTIVITY[local_hour] / peak
        accepted = np.concatenate([accepted, candidates[keep]])
    return accepted[:count]


def generate_realistic_legitimate_traffic(
    users: list[SimulatedUser],
    duration_hours: float = 24,
    average_requests_per_user: float = 2.0,
    seed: int = 42,
    *,
    busy_hours: bool = True,
    verify_probability: float = 0.9,
    retry_probability: float = 0.8,
    max_attempts: int = 2,
    mean_retry_delay_seconds: float = 60,
    primary_device_probability: float = 0.7,
) -> list[OTPRequest]:
    if not isfinite(duration_hours) or duration_hours <= 0:
        raise ValueError("duration_hours must be finite and positive")
    if not isfinite(average_requests_per_user) or average_requests_per_user < 0:
        raise ValueError("average_requests_per_user must be finite and non-negative")
    if not isinstance(busy_hours, bool):
        raise ValueError("busy_hours must be true or false")
    if type(max_attempts) is not int or max_attempts < 1:
        raise ValueError("max_attempts must be a positive integer")
    for name, value in (
        ("verify_probability", verify_probability),
        ("retry_probability", retry_probability),
        ("primary_device_probability", primary_device_probability),
    ):
        if not 0 <= value <= 1:
            raise ValueError(f"{name} must be between 0 and 1")
    if not isfinite(mean_retry_delay_seconds) or mean_retry_delay_seconds < 0:
        raise ValueError("mean_retry_delay_seconds must be finite and non-negative")

    session_rng = np.random.default_rng([seed, 0])
    attempt_rng = np.random.default_rng([seed, 1])
    total_seconds = duration_hours * 3600
    requests = []

    for user in users:
        session_count = int(session_rng.poisson(average_requests_per_user))
        if busy_hours:
            starts = _session_start_times(
                session_rng, session_count,
                UTC_OFFSET_HOURS.get(user.country, 0), total_seconds,
            )
        else:
            starts = session_rng.uniform(0, total_seconds, session_count)

        for start in starts:
            device = user.device_id
            if len(user.devices) > 1 and session_rng.random() >= primary_device_probability:
                device = str(session_rng.choice(user.devices[1:]))

            offset = float(start)
            for attempt in range(1, max_attempts + 1):
                verified = bool(attempt_rng.random() < verify_probability)
                requests.append(OTPRequest(
                    timestamp=START_TIME + timedelta(seconds=offset),
                    user_id=user.user_id,
                    device_id=device,
                    ip_address=user.ip_address,
                    ip_country=user.country,
                    destination_id=user.destination_id,
                    destination_country=user.country,
                    verified=verified,
                    is_attack=False,
                ))
                if verified or attempt == max_attempts:
                    break
                if attempt_rng.random() >= retry_probability:
                    break  # user gave up
                offset += RETRY_MIN_DELAY_SECONDS + attempt_rng.exponential(
                    mean_retry_delay_seconds
                )
                if offset >= total_seconds:
                    break  # retry would fall after the simulation ends

    requests.sort(key=lambda request: request.timestamp)
    return requests


if __name__ == "__main__":
    users = generate_realistic_users(number_of_users=1000, seed=42)
    requests = generate_realistic_legitimate_traffic(users, duration_hours=24, seed=42)

    verified = sum(r.verified for r in requests)
    second_device = sum(r.device_id.endswith("_b") for r in requests)
    by_hour = np.bincount([r.timestamp.hour for r in requests], minlength=24)

    print(f"Users: {len(users)}")
    print(f"OTP requests: {len(requests)}")
    print(f"Verified: {verified} ({verified / len(requests):.1%})")
    print(f"From a second device: {second_device}")
    print("Requests per UTC hour:", by_hour.tolist())
    print()
    for request in requests[:10]:
        print(request)
