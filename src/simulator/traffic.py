"""
Shared contracts for the simulator. Every module builds against these.

SAFETY: nothing in this project sends real SMS or touches a network.
"Sending" an OTP only adds its simulated cost to a running total.

Generator contract (legitimate.py, attacks.py):

    def generate_xxx(users, cfg: dict, rng: np.random.Generator,
                     start: datetime) -> list[OTPRequest]

    - Use the rng passed in (never `random` or a new default_rng) so one
      seed reproduces the whole run.
    - Timestamps are absolute, starting at `start`. Order doesn't matter;
      the runner merges and sorts all streams.
    - Leave request_id alone; the runner assigns it after merging.

Defense contract (defenses/*.py): subclass Defense below.
"""

from collections.abc import Iterable
from dataclasses import dataclass, asdict, replace
from datetime import datetime
from itertools import chain


@dataclass(frozen=True)
class DecisionRequest:
    """Request fields available before the simulator sends an OTP."""

    timestamp: datetime
    user_id: str
    device_id: str
    ip_address: str
    ip_country: str
    destination_id: str
    destination_country: str
    request_id: int


@dataclass
class OTPRequest:
    timestamp: datetime
    user_id: str
    device_id: str
    ip_address: str
    ip_country: str           # where the request comes from
    destination_id: str       # phone number the SMS goes to
    destination_country: str  # drives SMS cost and attacker payout
    verified: bool            # ground truth: was the OTP entered? Defenses must NOT read this in decide()
    is_attack: bool           # ground truth label. Defenses must NOT read this
    request_id: int = -1      # set by the runner after merging streams

    def for_decision(self) -> DecisionRequest:
        return DecisionRequest(
            timestamp=self.timestamp,
            user_id=self.user_id,
            device_id=self.device_id,
            ip_address=self.ip_address,
            ip_country=self.ip_country,
            destination_id=self.destination_id,
            destination_country=self.destination_country,
            request_id=self.request_id,
        )


@dataclass
class Decision:
    allow: bool
    score: float = 0.0  # higher = more suspicious; 0 if the defense doesn't score
    reason: str = ""    # e.g. "ip_rate>5/min"; empty if allowed


class Defense:
    """
    Online defense: sees requests one at a time in timestamp order and
    must decide without looking ahead. The runner creates a fresh instance
    per run, so keep all state on self.
    """

    name = "base"

    def decide(self, req: DecisionRequest) -> Decision:
        raise NotImplementedError

    def observe(self, req: DecisionRequest, verified: bool) -> None:
        """
        Called after decide() for allowed requests. The verified argument says
        whether the user entered the code. Override to learn from that outcome.
        """


# One row per (request, defense) in results CSV. evaluation/ reads only this.
RESULT_COLUMNS = [
    *OTPRequest.__dataclass_fields__,
    "scenario",
    "defense",
    "allowed",
    "score",
    "reason",
    "sms_cost",  # price of this SMS; incurred only if allowed
]


def requests_to_dicts(requests: list[OTPRequest]) -> list[dict]:
    return [asdict(r) for r in requests]


def merge(*streams: Iterable[OTPRequest]) -> list[OTPRequest]:
    """
    Combine generator outputs into one chronological stream with request_ids
    0..n-1. Equal timestamps keep argument order (stable sort), so results
    are reproducible. Returns copies; the input requests are not modified.
    """
    merged = sorted(chain(*streams), key=lambda r: r.timestamp)
    return [replace(r, request_id=i) for i, r in enumerate(merged)]


class SMSGateway:
    """
    Simulated SMS sender. send() never contacts a network or carrier;
    it only records what the message would have cost.
    """

    def __init__(self, cost_per_country: dict[str, float], default_cost: float):
        self.cost_per_country = cost_per_country
        self.default_cost = default_cost
        self.total_cost = 0.0
        self.sent = 0

    def price(self, req: OTPRequest) -> float:
        return self.cost_per_country.get(req.destination_country, self.default_cost)

    def send(self, req: OTPRequest) -> float:
        cost = self.price(req)
        self.total_cost += cost
        self.sent += 1
        return cost
