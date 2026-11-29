"""Run the default high-volume comparison with python -m experiments.train_ml."""

import argparse
from collections.abc import Iterator
from itertools import chain
from pathlib import Path

from joblib import dump

from src.simulator.attacks import generate_high_volume_attack
from src.simulator.legitimate import generate_legitimate_traffic
from src.simulator.traffic import OTPRequest
from src.simulator.users import generate_simulated_users

from .ml_pipeline import Evaluation, fit_comparison, run_experiment

TRAIN_SEED = 42
VALIDATION_SEED = 43
FPR_BUDGET = 0.01


def high_volume_traffic(seed: int) -> Iterator[OTPRequest]:
    """Generate one seeded day using the current simulator defaults."""
    users = generate_simulated_users(10_000, seed=3 * seed)
    return chain(
        generate_legitimate_traffic(users, seed=3 * seed + 1),
        generate_high_volume_attack(users, seed=3 * seed + 2),
    )


def _print_evaluation(name: str, result: Evaluation) -> None:
    print(
        f"{name:<18} threshold={result.threshold!r}  "
        f"precision={result.precision:.2%}  recall={result.recall:.2%}  "
        f"false positive rate={result.false_positive_rate:.2%}"
    )
    print(
        f"  TP={result.true_positives:,}  FP={result.false_positives:,}  "
        f"FN={result.false_negatives:,}  TN={result.true_negatives:,}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save-calibration", type=Path, help="save the fitted model and cutoffs")
    args = parser.parse_args()

    if args.save_calibration is not None:
        calibration = fit_comparison(
            train=high_volume_traffic(TRAIN_SEED),
            validation=high_volume_traffic(VALIDATION_SEED),
            max_validation_fpr=FPR_BUDGET,
        )
        args.save_calibration.parent.mkdir(parents=True, exist_ok=True)
        dump(calibration, args.save_calibration)
        print(f"Saved model and validation cutoffs to {args.save_calibration}")
        return

    result = run_experiment(
        train=high_volume_traffic(TRAIN_SEED),
        validation=high_volume_traffic(VALIDATION_SEED),
        test=high_volume_traffic(44),
        max_validation_fpr=FPR_BUDGET,
    )
    train, validation, test = result.split_sizes
    print(f"Requests: {train:,} train, {validation:,} validation, {test:,} test")
    print(f"Held-out results (validation FPR budget: {FPR_BUDGET:.0%})")
    _print_evaluation("Random Forest", result.random_forest)
    _print_evaluation("Device count rule", result.device_rule)


if __name__ == "__main__":
    main()
