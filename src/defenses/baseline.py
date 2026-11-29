from ..simulator.traffic import Decision, Defense, OTPRequest


class NoDefense(Defense):
    """Allows everything. The cost baseline every other defense is compared to."""

    name = "none"

    def decide(self, req: OTPRequest) -> Decision:
        return Decision(allow=True)
