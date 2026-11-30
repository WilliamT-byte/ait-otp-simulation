import csv
import json
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from experiments.compare_defenses import run_comparison
from src.defenses.ml import MLDetector


SCENARIO = {
    "name": "small",
    "type": "high_volume",
    "number_of_attackers": 3,
    "requests_per_attacker": 25,
    "timing_pattern": "burst",
}


def configuration():
    return {
        "simulation": {"duration_hours": 2, "random_seed": 42},
        "users": {"number": 80},
        "legitimate_traffic": {"average_requests_per_user_per_day": 24},
        "attacks": [dict(SCENARIO), dict(SCENARIO, name="repeat")],
        "defenses": ["none", "device_count", "rate_limit", "ml"],
        "rate_limit": {"limits": {"device": {"threshold": 2, "window_seconds": 3600}}},
        "cost": {"default_sms_cost": 0.0075},
        "experiment": {
            "training_seed": 100,
            "validation_seed": 200,
            "evaluation_seeds": [300, 400],
            "max_validation_fpr": 0.01,
            "model_seed": 42,
        },
    }


def read_rows(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


class ComparisonTests(TestCase):
    def test_comparison_fits_once_and_replays_each_seed_with_fresh_state(self):
        cfg = configuration()
        original_fit = MLDetector.fit
        with TemporaryDirectory() as directory:
            out = Path(directory) / "comparison"
            with patch.object(MLDetector, "fit", autospec=True, side_effect=original_fit) as fit:
                run_comparison(cfg, out)
            fit.assert_called_once()

            metadata = json.loads((out / "run.json").read_text())
            self.assertEqual(metadata["configuration"], cfg)
            self.assertEqual(
                set(metadata["cutoffs"]), {"device_count", "rate_limit", "ml"}
            )
            self.assertTrue(all(
                rate <= 0.01 for rate in metadata["validation_false_positive_rates"].values()
            ))
            metrics = read_rows(out / "metrics.csv")
            self.assertEqual(len(metrics), 16)
            for seed in (300, 400):
                events = read_rows(out / f"seed-{seed}" / "results.csv")
                first = [dict(row, scenario="repeat") for row in events if row["scenario"] == "small"]
                repeat = [row for row in events if row["scenario"] == "repeat"]
                self.assertEqual(first, repeat)
                for index in range(0, len(first), 4):
                    event_rows = first[index:index + 4]
                    self.assertEqual([row["defense"] for row in event_rows], cfg["defenses"])
                    self.assertEqual(len({row["request_id"] for row in event_rows}), 1)

            self.assertNotEqual(
                (out / "seed-300" / "results.csv").read_bytes(),
                (out / "seed-400" / "results.csv").read_bytes(),
            )

    def test_metrics_are_reproducible_and_match_the_request_log(self):
        cfg = configuration()
        with TemporaryDirectory() as directory:
            first = Path(directory) / "first"
            second = Path(directory) / "second"
            run_comparison(cfg, first)
            run_comparison(cfg, second)
            for path in ("metrics.csv", "run.json", "seed-300/results.csv", "seed-400/results.csv"):
                self.assertEqual((first / path).read_bytes(), (second / path).read_bytes())

            metric = next(row for row in read_rows(first / "metrics.csv")
                          if (row["seed"], row["scenario"], row["defense"]) == ("300", "small", "ml"))
            requests = [row for row in read_rows(first / "seed-300" / "results.csv")
                        if row["scenario"] == "small" and row["defense"] == "ml"]
            attacks = [row for row in requests if row["is_attack"] == "True"]
            blocked = [row for row in attacks if row["allowed"] == "False"]
            avoided = sum(Decimal(row["sms_cost"]) for row in blocked)
            spent = sum(Decimal(row["sms_cost"]) for row in requests if row["allowed"] == "True")
            self.assertEqual(int(metric["true_positives"]), len(blocked))
            self.assertEqual(float(metric["recall"]), len(blocked) / len(attacks))
            self.assertEqual(Decimal(metric["attack_cost_avoided"]), avoided)
            self.assertEqual(Decimal(metric["sms_cost"]), spent)
            first_attack = datetime.fromisoformat(attacks[0]["timestamp"])
            first_block = datetime.fromisoformat(blocked[0]["timestamp"])
            self.assertEqual(
                float(metric["first_detection_seconds"]), (first_block - first_attack).total_seconds()
            )

    def test_rejects_overlapping_generator_seeds_before_writing_results(self):
        cfg = configuration()
        cfg["experiment"]["evaluation_seeds"] = [201, 300]
        with TemporaryDirectory() as directory:
            out = Path(directory) / "comparison"
            with self.assertRaisesRegex(ValueError, "overlap"):
                run_comparison(cfg, out)
            self.assertFalse(out.exists())

    def test_existing_output_is_preserved(self):
        with TemporaryDirectory() as directory:
            out = Path(directory)
            original = out / "metrics.csv"
            original.write_text("original\n")
            with self.assertRaises(FileExistsError):
                run_comparison(configuration(), out)
            self.assertEqual(original.read_text(), "original\n")
