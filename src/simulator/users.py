from dataclasses import dataclass, asdict
import random

import numpy as np

# Rough share of users per country (sums to 1). The US dominates, as it
# would for a US-based service, instead of every country being equally likely.
COUNTRY_WEIGHTS = {
    "US": 0.40,
    "GB": 0.12,
    "DE": 0.10,
    "CA": 0.08,
    "FR": 0.08,
    "JP": 0.08,
    "KR": 0.07,
    "AU": 0.07,
}

# UTC offset (hours) for each country in January. The simulation starts at
# 2026-01-01 00:00 UTC, so this turns simulated time into local time.
UTC_OFFSET_HOURS = {
    "US": -6,
    "GB": 0,
    "DE": 1,
    "CA": -5,
    "FR": 1,
    "JP": 9,
    "KR": 9,
    "AU": 11,
}


@dataclass
class SimulatedUser:
    user_id: str
    device_id: str          # primary device
    ip_address: str
    destination_id: str     # phone number the OTP is sent to
    country: str
    devices: tuple[str, ...] = ()  # all of this user's devices, primary first

    def __post_init__(self) -> None:
        if not self.devices:
            self.devices = (self.device_id,)


def generate_id(prefix: str, number: int) -> str:
    return f"{prefix}_{number:06d}"


def generate_simulated_users(
    number_of_users: int,
    seed: int = 42,
) -> list[SimulatedUser]:
    """Generate the original single-device population in its seeded order."""
    rng = random.Random(seed)
    countries = ("US", "CA", "GB", "AU", "DE", "FR", "JP", "KR")
    return [
        SimulatedUser(
            user_id=generate_id("user", i),
            device_id=generate_id("device", i),
            ip_address=f"192.0.2.{i % 254 + 1}",
            destination_id=generate_id("destination", i),
            country=rng.choice(countries),
        )
        for i in range(1, number_of_users + 1)
    ]


def generate_realistic_users(
    number_of_users: int,
    seed: int = 42,
    *,
    two_device_fraction: float = 0.3,
) -> list[SimulatedUser]:
    if number_of_users < 0:
        raise ValueError("number_of_users cannot be negative")
    if not 0 <= two_device_fraction <= 1:
        raise ValueError("two_device_fraction must be between 0 and 1")

    rng = np.random.default_rng(seed)
    countries = list(COUNTRY_WEIGHTS)
    weights = list(COUNTRY_WEIGHTS.values())

    users = []
    for i in range(1, number_of_users + 1):
        device_id = generate_id("device", i)
        devices = (device_id,)
        if rng.random() < two_device_fraction:
            devices += (f"{device_id}_b",)

        users.append(SimulatedUser(
            user_id=generate_id("user", i),
            device_id=device_id,
            ip_address=f"192.0.2.{i % 254 + 1}",
            destination_id=generate_id("destination", i),
            country=str(rng.choice(countries, p=weights)),
            devices=devices,
        ))

    return users


def users_to_dicts(users: list[SimulatedUser]) -> list[dict]:
    return [asdict(user) for user in users]


if __name__ == "__main__":
    for user in generate_realistic_users(number_of_users=10, seed=42):
        print(user)
