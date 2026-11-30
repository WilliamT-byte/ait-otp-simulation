"""
Main simulation runner.

    python -m src.run --config config/simulation_config.yaml --out results

Generates legitimate traffic once, then for every attack scenario in the
config merges it with that scenario's attack traffic and replays the
combined stream, in timestamp order, through every configured defense.
Writes one row per (request, defense) to <out>/results.csv.

No real SMS is ever sent; see SMSGateway.
"""

import argparse
import csv
from collections.abc import Callable
from pathlib import Path

import yaml

from .defenses.baseline import DeviceCountDefense, NoDefense
from .simulator.attacks import (
    generate_distributed_attack,
    generate_high_volume_attack,
    generate_low_and_slow_attack,
)
from .simulator.legitimate import generate_legitimate_traffic
from .simulator.traffic import RESULT_COLUMNS, Defense, OTPRequest, SMSGateway, merge
from .simulator.users import generate_simulated_users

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
    hours = cfg["simulation"]["duration_hours"]
    users = generate_simulated_users(cfg["users"]["number"], seed=seed)
    legit = generate_legitimate_traffic(
        users,
        duration_hours=hours,
        average_requests_per_user=(
            cfg["legitimate_traffic"]["average_requests_per_user_per_day"] * hours / 24
        ),
        seed=seed + 1,
    )
    params = {k: v for k, v in attack.items() if k not in ("type", "name")}
    if attack["type"] not in ATTACKS:
        raise ValueError(f"Unknown attack type {attack['type']!r}; choose from {sorted(ATTACKS)}")
    attacks = ATTACKS[attack["type"]](users, duration_hours=hours, seed=seed + 2, **params)
    return merge(legit, attacks)


def build_defense(name: str, cfg: dict, attack: dict) -> Defense:
    """Fresh defense instance per run. Add new defenses here."""
    if name == "none":
        return NoDefense()
    if name == "device_count":
        return DeviceCountDefense(threshold=cfg.get("device_count", {}).get("threshold", 2))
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
    raise ValueError(f"Unknown defense {name!r}; choose from ['device_count', 'ml', 'none']")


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


def summarize(rows: list[dict]) -> str:
    """Report detection, false positives, simulated latency, and SMS costs."""
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        groups.setdefault((r["scenario"], r["defense"]), []).append(r)

    lines = [
        f"{'scenario':<20} {'defense':<12} {'attacks blocked':>16} "
        f"{'legit blocked':>14} {'first detection (s)':>19} "
        f"{'SMS cost':>10} {'cost prevented':>15}"
    ]
    for (scenario, defense), group in groups.items():
        attacks = [r for r in group if r["is_attack"]]
        legit = [r for r in group if not r["is_attack"]]
        blocked_attacks = [r for r in attacks if not r["allowed"]]
        latency = "N/A"
        if blocked_attacks:
            first_attack = min(r["timestamp"] for r in attacks)
            first_detection = min(r["timestamp"] for r in blocked_attacks)
            latency = f"{(first_detection - first_attack).total_seconds():.2f}"
        blocked_legit = sum(not r["allowed"] for r in legit)
        incurred = sum(r["sms_cost"] for r in group if r["allowed"])
        prevented = sum(r["sms_cost"] for r in group if not r["allowed"])
        lines.append(
            f"{scenario:<20} {defense:<12} "
            f"{len(blocked_attacks) / max(len(attacks), 1):>16.2%} "
            f"{blocked_legit / max(len(legit), 1):>14.2%} {latency:>19} "
            f"{'$' + format(incurred, ',.2f'):>10} {'$' + format(prevented, ',.2f'):>15}"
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
