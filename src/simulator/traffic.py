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

from dataclasses import dataclass, asdict
from datetime import datetime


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

    def decide(self, req: OTPRequest) -> Decision:
        raise NotImplementedError

    def observe(self, req: OTPRequest) -> None:
        """
        Called after decide() for allowed requests, with req.verified now
        fair to read (the user did or didn't enter the code). Override to
        learn from verification outcomes; ignore otherwise.
        """


# One row per (request, defense) in results CSV. evaluation/ reads only this.
RESULT_COLUMNS = [
    *OTPRequest.__dataclass_fields__,
    "defense",
    "allowed",
    "score",
    "reason",
    "sms_cost",  # cost actually incurred: 0 if blocked
]


def requests_to_dicts(requests: list[OTPRequest]) -> list[dict]:
    return [asdict(r) for r in requests]
