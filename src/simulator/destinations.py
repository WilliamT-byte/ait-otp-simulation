"""Assign offline requests to a shared pool of synthetic destination IDs."""

from collections.abc import Iterable, Iterator
from dataclasses import replace
from hashlib import blake2b

from .traffic import OTPRequest


def assign_shared_destinations(
    requests: Iterable[OTPRequest], *, seed: int, per_country: int
) -> Iterator[OTPRequest]:
    if type(per_country) is not int or per_country < 1:
        raise ValueError("shared_destinations_per_country must be a positive integer")

    for request in requests:
        country = request.destination_country
        # Key by the original destination so retries retain the same mapping.
        key = f"{seed}:{country}:{request.destination_id}".encode()
        digest = blake2b(key, digest_size=8).digest()
        slot = int.from_bytes(digest, "big") % per_country
        yield replace(request, destination_id=f"shared_destination_{country}_{slot:06d}")
