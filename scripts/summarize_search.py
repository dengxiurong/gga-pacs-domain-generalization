"""Summarize historical GGA searches without training."""

import argparse
import csv
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIELDS = (
    "gga_candidate_count",
    "gga_accepted_count",
    "gga_search_time_sec",
    "gga_accept_rate",
    "gga_min_sim_initial",
    "gga_min_sim_best",
    "gga_mean_sim_initial",
    "gga_mean_sim_best",
    "gga_search_gain_min",
    "gga_search_gain_mean",
    "gga_ema_gain",
    "gga_ema_accept_rate",
    "gga_next_budget",
)
STABILITY = (
    "gga_search_gain_min",
    "gga_ema_gain",
    "gga_accept_rate",
    "gga_ema_accept_rate",
    "gga_next_budget",
)


def summarize(path: Path) -> list[dict[str, str | int | float]]:
    """Pool equal-length trajectories; compute variability within each fold."""
    groups = defaultdict(list)
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            groups[(row["method"], int(row["seed"]), row["target"])].append(row)
    methods = defaultdict(list)
    for (method, seed, target), rows in groups.items():
        if sorted(int(row["step"]) for row in rows) != list(range(100, 201)):
            raise ValueError(f"Incomplete search trajectory: {method}/{seed}/{target}")
        methods[method].append(rows)
    result = []
    for method, trajectories in sorted(methods.items()):
        if len(trajectories) != 12:
            raise ValueError(f"Expected 12 trajectories for {method}")
        records = [row for trajectory in trajectories for row in trajectory]
        summary = {"method": method, "trajectories": 12, "events": len(records)}
        for field in FIELDS:
            values = [float(row[field]) for row in records if row[field] != ""]
            summary[f"{field}_mean"] = statistics.mean(values) if values else ""
        summary["weighted_accept_rate"] = sum(
            float(row["gga_accepted_count"]) for row in records
        ) / sum(float(row["gga_candidate_count"]) for row in records)
        summary["total_search_time_sec"] = sum(
            float(row["gga_search_time_sec"]) for row in records
        )
        for field in STABILITY:
            values = [
                statistics.pstdev(float(row[field]) for row in trajectory)
                for trajectory in trajectories
                if all(row[field] != "" for row in trajectory)
            ]
            summary[f"{field}_within_fold_population_std_mean"] = (
                statistics.mean(values) if values else ""
            )
        result.append(summary)
    return result


def main() -> None:
    """Print or save the process diagnostics summary."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, default=ROOT / "results/pacs/search_diagnostics.csv"
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rows = summarize(args.input)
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
