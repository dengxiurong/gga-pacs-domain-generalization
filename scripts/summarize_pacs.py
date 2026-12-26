"""Recompute PACS accuracy summaries from the archived checkpoint metrics."""

import argparse
import csv
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METRICS = ("test_in", "test_out", "test_target_all")
TARGETS = {"art_painting", "cartoon", "photo", "sketch"}


def summarize(path: Path, selection: str) -> list[dict[str, str | int | float]]:
    """Select per-fold records and aggregate four folds before three seeds.

    Returned means and sample standard deviations use percentage units.
    """
    folds = defaultdict(list)
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            folds[(row["method"], int(row["seed"]), row["target"])].append(row)
    seeds = defaultdict(dict)
    for (method, seed, target), records in folds.items():
        steps = [int(row["step"]) for row in records]
        if sorted(steps) != list(range(0, 5001, 50)):
            raise ValueError(f"Incomplete or duplicated fold: {method}/{seed}/{target}")
        if selection == "final":
            chosen = max(records, key=lambda row: int(row["step"]))
        elif selection == "source":
            chosen = max(
                records, key=lambda row: (float(row["train_out"]), -int(row["step"]))
            )
        else:
            raise ValueError(f"Unknown selection: {selection}")
        seeds[(method, seed)][target] = chosen
    method_values = defaultdict(dict)
    for (method, seed), records in seeds.items():
        if set(records) != TARGETS:
            raise ValueError(f"Incomplete target domains: {method}/{seed}")
        method_values[method][seed] = {
            metric: 100
            * statistics.mean(float(row[metric]) for row in records.values())
            for metric in METRICS
        }
    result = []
    for method, records in sorted(method_values.items()):
        if set(records) != {0, 1, 2}:
            raise ValueError(f"Incomplete seed set: {method}")
        row = {"method": method, "selection": selection, "n_seeds": len(records)}
        for metric in METRICS:
            values = [record[metric] for record in records.values()]
            row[f"{metric}_mean_pct"] = round(statistics.mean(values), 6)
            row[f"{metric}_std_pct"] = round(statistics.stdev(values), 6)
        result.append(row)
    return result


def main() -> None:
    """Write both selection protocols to a CSV or standard output."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, default=ROOT / "results/pacs/checkpoint_accuracy.csv"
    )
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    rows = [
        *summarize(args.input, "final"),
        *summarize(args.input, "source"),
    ]
    if args.output is None:
        writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    else:
        with args.output.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
