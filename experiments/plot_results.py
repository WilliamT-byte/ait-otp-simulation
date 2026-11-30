"""Summarize multi-seed comparison metrics and draw a static comparison."""

import argparse
import csv
from collections.abc import Iterable
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory


_RATES = ("recall", "false_positive_rate")
_LATENCY = "first_detection_seconds"
_DEFENSE_LABELS = {
    "none": "No defense",
    "device_count": "Device count",
    "rate_limit": "Configurable limits",
    "ml": "Random Forest",
    "risk_rules": "Risk rules",
    "ml_expanded": "Expanded forest",
}


def group_metrics(rows: Iterable[dict]) -> dict[tuple[str, str], dict[int, dict]]:
    groups: dict[tuple[str, str], dict[int, dict]] = {}
    for row in rows:
        key = (row["scenario"], row["defense"])
        seed = int(row["seed"])
        by_seed = groups.setdefault(key, {})
        if seed in by_seed:
            raise ValueError(f"Duplicate metrics row for {key} on seed {seed}")
        by_seed[seed] = row
    if not groups:
        raise ValueError("The metrics CSV contains no rows")
    return groups


def _values(rows: Iterable[dict], metric: str) -> list[float]:
    return [float(row[metric]) for row in rows if row[metric] not in ("N/A", "")]


def summarize_groups(groups: dict[tuple[str, str], dict[int, dict]]) -> list[dict]:
    records = []
    for (scenario, defense), by_seed in groups.items():
        record = {
            "scenario": scenario,
            "defense": defense,
            "seeds": len(by_seed),
            "seeds_with_detection": len(_values(by_seed.values(), _LATENCY)),
        }
        for metric in (*_RATES, _LATENCY):
            values = _values(by_seed.values(), metric)
            record.update({
                f"{metric}_mean": mean(values) if values else "N/A",
                f"{metric}_range_min": min(values) if values else "N/A",
                f"{metric}_range_max": max(values) if values else "N/A",
            })
        records.append(record)
    return records


def _draw(groups: dict[tuple[str, str], dict[int, dict]], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    scenarios = list(dict.fromkeys(scenario for scenario, _ in groups))
    max_fpr = max(
        (value for group in groups.values() for value in _values(group.values(), _RATES[1])),
        default=0,
    )
    fig, axes = plt.subplots(
        len(scenarios), 2, figsize=(10, 2.5 * len(scenarios)),
        squeeze=False, layout="constrained",
    )
    fig.suptitle("Defense performance across held-out seeds\nDots show seeds. Diamonds show means.")

    for scenario, (recall_axis, fpr_axis) in zip(scenarios, axes):
        defenses = [defense for workload, defense in groups if workload == scenario]
        for axis, metric, title, right in (
            (recall_axis, _RATES[0], "Attack recall", 102),
            (fpr_axis, _RATES[1], "False-positive rate", max(1, 108 * max_fpr)),
        ):
            axis.set_title(f"{scenario.replace('_', ' ').capitalize()} — {title}", loc="left")
            axis.set_xlabel("Percent")
            axis.set_xlim(-0.02 * right, right)
            axis.grid(axis="x", alpha=0.2)
            labels = [_DEFENSE_LABELS.get(name, name) for name in defenses]
            axis.set_yticks(range(len(labels)), labels if axis is recall_axis else None)
            axis.tick_params(axis="y", labelleft=axis is recall_axis)
            axis.set_ylim(len(labels) - 0.5, -0.5)
            for index, defense in enumerate(defenses):
                values = [100 * value for value in _values(groups[scenario, defense].values(), metric)]
                if not values:
                    continue
                axis.hlines(index, min(values), max(values), color="#68a4bf", linewidth=1.5)
                spacing = min(0.08, 0.6 / len(values))
                offsets = [index + spacing * (i - (len(values) - 1) / 2) for i in range(len(values))]
                axis.scatter(values, offsets, s=22, color="#28708f", alpha=0.65, zorder=3)
                axis.scatter(mean(values), index, marker="D", s=27, color="#172b48", zorder=4)

    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_comparison(metrics_csv: Path, out: Path) -> None:
    if out.exists():
        raise FileExistsError(f"Chart output already exists: {out}")
    with metrics_csv.open(newline="") as file:
        groups = group_metrics(csv.DictReader(file))
    summary = summarize_groups(groups)

    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=f".{out.name}-") as temporary:
        pending = Path(temporary)
        _draw(groups, pending / "recall-and-false-positives.png")
        with (pending / "summary.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(summary[0]))
            writer.writeheader()
            writer.writerows(summary)
        pending.rename(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics_csv", type=Path)
    parser.add_argument("--out", required=True, type=Path, help="new directory for charts and summary")
    args = parser.parse_args()
    try:
        plot_comparison(args.metrics_csv, args.out)
    except ModuleNotFoundError:
        parser.error("Install the plotting dependencies with pip install -r requirements-viz.txt")
    except (KeyError, ValueError, OSError) as error:
        parser.error(str(error))
    print(f"Wrote chart and seed summary to {args.out}")


if __name__ == "__main__":
    main()
