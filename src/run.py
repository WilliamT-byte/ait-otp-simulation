"""
Main simulation runner.

    python -m src.run --config config/simulation_config.yaml --out results

For each attack scenario, generates and merges both streams, then replays
the combined stream in timestamp order through every configured defense.
Writes one row per (request, defense) to <out>/results.csv.

No real SMS is ever sent; see SMSGateway.
"""

import argparse
import csv
from collections.abc import Callable
from itertools import chain
from pathlib import Path

import yaml

from .defenses.baseline import DeviceCountDefense, NoDefense, RateLimitDefense
from .defenses.rules import RiskRulesDefense
from .evaluation.metrics import summarize_rows
from .simulator.attacks import (
    generate_distributed_attack,
    generate_high_volume_attack,
    generate_low_and_slow_attack,
)
from .simulator.destinations import assign_shared_destinations
from .simulator.legitimate import (
    generate_legitimate_traffic,
    generate_realistic_legitimate_traffic,
)
from .simulator.traffic import RESULT_COLUMNS, Defense, OTPRequest, SMSGateway, merge
from .simulator.users import generate_realistic_users, generate_simulated_users

# Scenario `type` in the config -> generator. Add new attack generators here.
ATTACKS = {
    "high_volume": generate_high_volume_attack,
    "distributed": generate_distributed_attack,
    "low_and_slow": generate_low_and_slow_attack,
}

TRAINING_SEED_OFFSET = 1000  # ML trains on a separate run, never on the test traffic


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def scenario_name(attack: dict) -> str:
    return attack.get("name", attack["type"])


def generate_traffic(cfg: dict, attack: dict, seed: int) -> list[OTPRequest]:
    """One simulated run: legitimate traffic plus one attack scenario."""
    simulation = cfg["simulation"]
    hours = simulation["duration_hours"]
    number_of_users = cfg["users"]["number"]
    settings = dict(cfg["legitimate_traffic"])
    profile = settings.pop("profile", "legacy")
    average = settings.pop("average_requests_per_user_per_day") * hours / 24
    attack_users = generate_simulated_users(number_of_users, seed=seed)
    if profile == "legacy":
        legit = generate_legitimate_traffic(attack_users, hours, average, seed + 1)
    elif profile == "realistic":
        legitimate_users = generate_realistic_users(
            number_of_users,
            seed=seed,
            two_device_fraction=settings.pop("two_device_fraction", 0.3),
        )
        legit = generate_realistic_legitimate_traffic(
            legitimate_users, hours, average, seed + 1, **settings,
        )
    else:
        raise ValueError(f"Unknown legitimate traffic profile {profile!r}; choose legacy or realistic")
    params = {k: v for k, v in attack.items() if k not in ("type", "name")}
    if attack["type"] not in ATTACKS:
        raise ValueError(f"Unknown attack type {attack['type']!r}; choose from {sorted(ATTACKS)}")
    attacks = ATTACKS[attack["type"]](attack_users, duration_hours=hours, seed=seed + 2, **params)
    if "shared_destinations_per_country" in simulation:
        return merge(assign_shared_destinations(
            chain(legit, attacks), seed=seed, per_country=simulation["shared_destinations_per_country"],
        ))
    return merge(legit, attacks)


def build_defense(name: str, cfg: dict, attack: dict) -> Defense:
    """Fresh defense instance per run. Add new defenses here."""
    if name == "none":
        return NoDefense()
    if name == "device_count":
        return DeviceCountDefense(threshold=cfg.get("device_count", {}).get("threshold", 2))
    if name == "rate_limit":
        return RateLimitDefense.from_config(cfg.get("rate_limit"))
    if name == "risk_rules":
        return RiskRulesDefense.from_config(cfg.get("risk_rules"))
    if name == "ml":
        from .defenses.ml import MLDefense  # lazy: sklearn only needed for ml

        seed = cfg["simulation"]["random_seed"] + TRAINING_SEED_OFFSET
        # ponytail: trains on the same scenario it's tested on (optimistic);
        # add a `train_on` scenario option to test generalization.
        return MLDefense.train(
            generate_traffic(cfg, attack, seed),
            threshold=cfg["ml"]["threshold"],
            seed=seed,
        )
    raise ValueError(f"Unknown defense {name!r}; choose from ['device_count', 'ml', 'none', 'rate_limit', 'risk_rules']")


def replay(
    requests: list[OTPRequest], defenses: list[tuple[Defense, SMSGateway]], scenario: str
) -> list[dict]:
    rows = []
    for req in requests:
        decision_request = req.for_decision()
        for defense, gateway in defenses:
            decision = defense.decide(decision_request)
            if decision.allow:
                gateway.send(req)
                defense.observe(decision_request, req.verified)
            rows.append({
                **vars(req),
                "scenario": scenario,
                "defense": defense.name,
                "allowed": decision.allow,
                "score": decision.score,
                "reason": decision.reason,
                "sms_cost": gateway.price(req),
            })
    return rows


def simulate(
    cfg: dict,
    *,
    defense_factory: Callable[[str, dict, dict], Defense] = build_defense,
) -> list[dict]:
    seed = cfg["simulation"]["random_seed"]
    costs = cfg["cost"]
    rows = []
    for attack in cfg["attacks"]:
        requests = generate_traffic(cfg, attack, seed)
        defenses = [
            (defense_factory(name, cfg, attack), SMSGateway(
                costs.get("sms_cost_per_country") or {}, costs["default_sms_cost"]
            ))
            for name in cfg["defenses"]
        ]
        rows.extend(replay(requests, defenses, scenario_name(attack)))
    return rows


def _format_rate(rate: float | None) -> str:
    return "N/A" if rate is None else f"{rate:.2%}"


def summarize(rows: list[dict]) -> str:
    """Report detection, false positives, simulated latency, and SMS costs."""
    lines = [
        f"{'scenario':<20} {'defense':<12} {'attacks blocked':>16} "
        f"{'legit blocked':>14} {'first detection (s)':>19} "
        f"{'SMS cost':>10} {'cost prevented':>15}"
    ]
    for (scenario, defense), metrics in summarize_rows(rows).items():
        elapsed = metrics.first_detection_seconds
        latency = "N/A" if elapsed is None else f"{elapsed:.2f}"
        incurred = f"${metrics.sms_cost:,.2f}"
        prevented = f"${metrics.cost_prevented:,.2f}"
        lines.append(
            f"{scenario:<20} {defense:<12} "
            f"{_format_rate(metrics.recall):>16} "
            f"{_format_rate(metrics.false_positive_rate):>14} {latency:>19} "
            f"{incurred:>10} {prevented:>15}"
        )
    return "\n".join(lines)


def write_results(rows: list[dict], out_dir: str) -> Path:
    path = Path(out_dir) / "results.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run the AIT/OTP simulation.")
    parser.add_argument(
        "--config", default="config/simulation_config.yaml",
        help="YAML config file (default: %(default)s)",
    )
    parser.add_argument(
        "--out", default="results",
        help="directory for results.csv (default: %(default)s)",
    )
    args = parser.parse_args(argv)

    rows = simulate(load_config(args.config))
    path = write_results(rows, args.out)
    print(summarize(rows))
    print(f"\nWrote {len(rows):,} rows to {path}")


if __name__ == "__main__":
    main()
