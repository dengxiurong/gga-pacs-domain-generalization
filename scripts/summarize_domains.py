"""Compute per-domain and worst-domain metrics from historical selected rows."""

import argparse
import csv
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGETS = ("art_painting", "cartoon", "photo", "sketch")


def summarize(path: Path, selection: str) -> list[dict[str, str | int | float]]:
    """Aggregate complete-target accuracy by domain over three seeds."""
    records = defaultdict(dict)
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            key = (int(row["seed"]), row["target"])
            method = row["method"]
            if key in records[method]:
                raise ValueError(f"Duplicate selected row: {method}/{key}")
            records[method][key] = float(row["test_target_all"]) * 100
    expected = {(seed, target) for seed in range(3) for target in TARGETS}
    result = []
    for method, values in sorted(records.items()):
        if set(values) != expected:
            raise ValueError(f"Incomplete seed/domain set: {method}")
        row = {"method": method, "selection": selection, "n_seeds": 3}
        means = {}
        for target in TARGETS:
            series = [values[seed, target] for seed in range(3)]
            means[target] = statistics.mean(series)
            row[f"{target}_mean_pct"] = round(means[target], 6)
            row[f"{target}_std_pct"] = round(statistics.stdev(series), 6)
        row["macro_mean_pct"] = round(statistics.mean(means.values()), 6)
        worst_domain = min(means, key=means.__getitem__)
        row["worst_domain"] = worst_domain
        row["worst_domain_mean_pct"] = round(means[worst_domain], 6)
        seed_worst = [
            min(values[seed, target] for target in TARGETS) for seed in range(3)
        ]
        row["seed_worst_mean_pct"] = round(statistics.mean(seed_worst), 6)
        row["seed_worst_std_pct"] = round(statistics.stdev(seed_worst), 6)
        result.append(row)
    return result


def main() -> None:
    """Print the summary or write a requested CSV file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "results/pacs")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rows = [
        *summarize(args.data_dir / "final_accuracy.csv", "final"),
        *summarize(args.data_dir / "source_selected_accuracy.csv", "source"),
    ]
    if args.output is None:
        writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    else:
        with args.output.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle, fieldnames=list(rows[0]), lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
