"""Replay held-out scenarios using a saved calibration."""

import argparse

from joblib import load

from src.defenses.baseline import DeviceCountDefense
from src.defenses.ml import MLDefense
from src.run import build_defense, load_config, simulate, summarize, write_results
from src.simulator.traffic import Defense

from .ml_pipeline import Calibration
from .train_ml import TRAIN_SEED, VALIDATION_SEED


def evaluate(cfg: dict, calibration: Calibration) -> list[dict]:
    """Replay with fixed cutoffs and fresh detector state in every scenario."""

    def build(name: str, config: dict, attack: dict) -> Defense:
        if name == "ml":
            return MLDefense(calibration.model, threshold=calibration.forest_threshold)
        if name == "device_count":
            return DeviceCountDefense(threshold=calibration.device_threshold)
        return build_defense(name, config, attack)

    return simulate(cfg, defense_factory=build)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", required=True, help="calibration file saved by train_ml")
    parser.add_argument("--config", default="config/simulation_config.yaml")
    parser.add_argument("--out", default="results/held-out")
    args = parser.parse_args()

    cfg = load_config(args.config)
    # high_volume_traffic uses three consecutive generator seeds per split.
    if cfg["simulation"]["random_seed"] in {3 * TRAIN_SEED, 3 * VALIDATION_SEED}:
        parser.error("the simulation seed must differ from the calibration run seeds")

    calibration = load(args.calibration)
    rows = evaluate(cfg, calibration)
    print(
        f"Fixed cutoffs: ML {calibration.forest_threshold!r}, "
        f"device count {calibration.device_threshold:g}"
    )
    print(summarize(rows))
    print(f"\nWrote {len(rows):,} rows to {write_results(rows, args.out)}")


if __name__ == "__main__":
    main()
