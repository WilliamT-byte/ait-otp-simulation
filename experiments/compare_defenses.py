"""Calibrate available defenses once and compare them on held-out replay seeds."""

import argparse
import csv
import json
import subprocess
from datetime import timedelta
from functools import partial
from math import isinf
from pathlib import Path
from tempfile import TemporaryDirectory

from src.defenses.baseline import DeviceCountDefense, NoDefense, RateLimitDefense
from src.defenses.features import RequestHistory
from src.defenses.ml import FEATURE_NAMES, MLDefense, MLDetector
from src.defenses.ml_features import MLFeatureExtractor
from src.defenses.rules import RiskRulesDefense
from src.evaluation.metrics import summarize_rows
from src.run import generate_traffic, load_config, scenario_name, simulate, write_results
from src.simulator.traffic import Defense

from .ml_pipeline import choose_threshold


_EXPANDED_WINDOWS = {
    "ip": timedelta(seconds=300),
    "device": timedelta(seconds=3600),
    "account": timedelta(seconds=3600),
    "destination": timedelta(seconds=3600),
    "destination_country": timedelta(seconds=300),
}
_ML_CONFIGURATIONS = {
    "ml": (FEATURE_NAMES, MLFeatureExtractor),
    "ml_expanded": (tuple(_EXPANDED_WINDOWS), partial(RequestHistory, _EXPANDED_WINDOWS)),
}
_SUPPORTED_DEFENSES = {"none", "device_count", "rate_limit", "risk_rules", *_ML_CONFIGURATIONS}
_METRICS = (
    "true_positives", "false_positives", "false_negatives", "true_negatives",
    "precision", "recall", "false_positive_rate", "f1", "first_detection_seconds",
    "sms_cost", "attack_cost_avoided", "remaining_attack_cost",
    "legitimate_cost_avoided", "cost_prevented",
)


def _check_configuration(cfg: dict) -> None:
    defenses = cfg["defenses"]
    if not defenses or len(defenses) != len(set(defenses)):
        raise ValueError("Choose at least one defense and list each defense once")
    unsupported = set(defenses) - _SUPPORTED_DEFENSES
    if unsupported:
        raise ValueError(f"Unsupported comparison defenses: {', '.join(sorted(unsupported))}")

    scenarios = [scenario_name(scenario) for scenario in cfg["attacks"]]
    if not scenarios or len(scenarios) != len(set(scenarios)):
        raise ValueError("Choose at least one scenario and give each scenario a unique name")

    experiment = cfg["experiment"]
    evaluation = experiment["evaluation_seeds"]
    if not isinstance(evaluation, list) or not evaluation:
        raise ValueError("Provide at least one evaluation seed in evaluation_seeds")
    seeds = [experiment["training_seed"], experiment["validation_seed"], *evaluation]
    if any(type(seed) is not int or seed < 0 for seed in seeds):
        raise ValueError("Training, validation, and evaluation seeds must be nonnegative integers")
    ordered = sorted(seeds)
    # generate_traffic uses the base seed and the next two generator seeds.
    if any(right - left < 3 for left, right in zip(ordered, ordered[1:])):
        raise ValueError("Training, validation, and evaluation generator seeds must not overlap")

    budget = experiment["max_validation_fpr"]
    if type(budget) not in (int, float) or not 0 <= budget <= 1:
        raise ValueError("The validation false-positive budget must be between 0 and 1")


def _with_seed(cfg: dict, seed: int) -> dict:
    return {**cfg, "simulation": {**cfg["simulation"], "random_seed": seed}}


def _fit_forests(cfg: dict) -> dict[str, MLDetector]:
    experiment = cfg["experiment"]
    models = {
        name: MLDetector(seed=experiment["model_seed"], feature_names=_ML_CONFIGURATIONS[name][0])
        for name in cfg["defenses"] if name in _ML_CONFIGURATIONS
    }
    if not models:
        return models

    seed = experiment["training_seed"]
    training = _with_seed(cfg, seed)
    features = {name: [] for name in models}
    labels = []
    for scenario in training["attacks"]:
        extractors = {name: _ML_CONFIGURATIONS[name][1]() for name in models}
        for request in generate_traffic(training, scenario, seed):
            decision_request = request.for_decision()
            for name, extractor in extractors.items():
                features[name].append(extractor.observe(decision_request))
            labels.append(request.is_attack)
    for name, model in models.items():
        model.fit(features[name], labels)
    return models


def _defense_factory(models: dict[str, MLDetector], cutoffs: dict[str, float]):
    def build(name: str, cfg: dict, _scenario: dict) -> Defense:
        if name == "none":
            return NoDefense()
        cutoff = cutoffs[name]
        if name == "device_count":
            return DeviceCountDefense(threshold=cutoff)
        if name == "rate_limit":
            return RateLimitDefense.from_config(cfg.get("rate_limit"), cutoff=cutoff)
        if name == "risk_rules":
            return RiskRulesDefense.from_config(cfg.get("risk_rules"), cutoff=cutoff)
        if name in models:
            return MLDefense(
                models[name],
                threshold=cutoff,
                feature_extractor_factory=_ML_CONFIGURATIONS[name][1],
                name=name,
            )
        raise ValueError(f"No calibrated defense for {name!r}")

    return build


def _calibrate(cfg: dict, models: dict[str, MLDetector]) -> tuple[dict[str, float], dict[str, float]]:
    experiment = cfg["experiment"]
    active = [name for name in cfg["defenses"] if name != "none"]
    pairs = {name: ([], []) for name in active}
    if not pairs:
        return {}, {}
    validation = _with_seed(cfg, experiment["validation_seed"])
    allow_all = _defense_factory(models, dict.fromkeys(active, float("inf")))
    for row in simulate(validation, defense_factory=allow_all):
        if row["defense"] in pairs:
            labels, scores = pairs[row["defense"]]
            labels.append(row["is_attack"])
            scores.append(row["score"])

    cutoffs, validation_fpr = {}, {}
    for name, (labels, scores) in pairs.items():
        if set(labels) != {False, True}:
            raise ValueError("Validation traffic must contain both legitimate and attack requests")
        cutoff = choose_threshold(labels, scores, experiment["max_validation_fpr"])
        legitimate = [score for label, score in zip(labels, scores) if not label]
        cutoffs[name] = cutoff
        validation_fpr[name] = sum(score >= cutoff for score in legitimate) / len(legitimate)
    return cutoffs, validation_fpr


def _source_revision() -> dict:
    root = Path(__file__).resolve().parents[1]
    try:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True, stderr=subprocess.DEVNULL
        ).strip()
        changes = subprocess.check_output(
            ["git", "status", "--porcelain", "--", "src", "experiments", "config"],
            cwd=root, text=True, stderr=subprocess.DEVNULL,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        return {"revision": None, "dirty": None}
    return {"revision": revision, "dirty": bool(changes)}


def run_comparison(cfg: dict, out: Path) -> Path:
    """Write a complete comparison to a new directory and return its path."""
    _check_configuration(cfg)
    out = Path(out)
    if out.exists():
        raise FileExistsError(f"Comparison output already exists: {out}")
    models = _fit_forests(cfg)
    cutoffs, validation_fpr = _calibrate(cfg, models)
    build = _defense_factory(models, cutoffs)

    metadata = {
        "source": _source_revision(),
        "configuration": cfg,
        "feature_sets": {name: model.feature_names for name, model in models.items()},
        "cutoffs": {
            name: {"mode": "allow_all"} if isinf(cutoff) else {"mode": "threshold", "value": cutoff}
            for name, cutoff in cutoffs.items()
        },
        "validation_false_positive_rates": validation_fpr,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=f".{out.name}-") as temporary:
        pending = Path(temporary)
        with (pending / "metrics.csv").open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(("seed", "scenario", "defense", *_METRICS))
            for seed in cfg["experiment"]["evaluation_seeds"]:
                rows = simulate(_with_seed(cfg, seed), defense_factory=build)
                write_results(rows, pending / f"seed-{seed}")
                for (scenario, defense), metrics in summarize_rows(rows).items():
                    values = [getattr(metrics, metric) for metric in _METRICS]
                    writer.writerow((seed, scenario, defense, *(
                        "N/A" if value is None else value for value in values
                    )))
        (pending / "run.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
        pending.rename(out)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/baseline_comparison.yaml")
    parser.add_argument("--out", required=True, type=Path, help="new directory for comparison results")
    args = parser.parse_args()
    try:
        out = run_comparison(load_config(args.config), args.out)
    except (KeyError, ValueError, OSError) as error:
        parser.error(str(error))
    print(f"Wrote comparison metrics, run settings, and per-seed CSVs to {out}")


if __name__ == "__main__":
    main()
