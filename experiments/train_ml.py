"""Run the default high-volume comparison with python -m experiments.train_ml."""

from collections.abc import Iterator
from itertools import chain

from src.simulator.attacks import generate_high_volume_attack
from src.simulator.legitimate import generate_legitimate_traffic
from src.simulator.traffic import OTPRequest
from src.simulator.users import generate_simulated_users

from .ml_pipeline import Evaluation, run_experiment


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
    budget = 0.01
    result = run_experiment(
        train=high_volume_traffic(42),
        validation=high_volume_traffic(43),
        test=high_volume_traffic(44),
        max_validation_fpr=budget,
    )
    train, validation, test = result.split_sizes
    print(f"Requests: {train:,} train, {validation:,} validation, {test:,} test")
    print(f"Held-out results (validation FPR budget: {budget:.0%})")
    _print_evaluation("Random Forest", result.random_forest)
    _print_evaluation("Device count rule", result.device_rule)


if __name__ == "__main__":
    main()
