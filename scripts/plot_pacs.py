"""Render compact PACS figures from audited historical CSV tables."""

import argparse
import csv
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
LABELS = {
    "erm": "ERM",
    "gga_rho_1e5": "GGA 1e-5",
    "gga_rho_1e6": "GGA 1e-6",
    "gga_rho_1e4": "GGA 1e-4",
    "mean_global": "Mean+Global",
    "lc_gga_min": "LC-GGA",
    "min_global": "Min+Global",
    "v4_ema_budget": "V4 EMA+Budget",
    "v4_noema_budget": "NoEMA+Budget",
    "v4_ema_fixed": "EMA+Fixed",
    "v4_beta07": "Beta 0.7",
    "v4_beta099": "Beta 0.99",
}


def read_rows(path: Path) -> list[dict[str, str]]:
    """Read a UTF-8 CSV into records."""
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def plot_accuracy(data_dir: Path, output_dir: Path) -> None:
    """Compare the two historical checkpoint selection protocols."""
    rows = read_rows(data_dir / "accuracy_summary.csv")
    records = {(r["method"], r["selection"]): r for r in rows}
    fig, ax = plt.subplots(figsize=(9, 5.8))
    for selection, color, marker, shift in (
        ("final", "#254e70", "o", -0.12),
        ("source", "#a04b36", "s", 0.12),
    ):
        chosen = [records[(m, selection)] for m in LABELS]
        ax.errorbar(
            [float(r["test_target_all_mean_pct"]) for r in chosen],
            [i + shift for i in range(len(chosen))],
            xerr=[float(r["test_target_all_std_pct"]) for r in chosen],
            fmt=marker,
            color=color,
            capsize=3,
            label=selection,
        )
    ax.set_yticks(range(len(LABELS)), LABELS.values())
    ax.invert_yaxis()
    ax.set_xlabel("Full target accuracy (%) — mean ± seed SD")
    ax.legend()
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "accuracy.png", dpi=180)
    plt.close(fig)


def plot_search(data_dir: Path, output_dir: Path) -> None:
    """Plot observed search costs and pre/post gradient similarity."""
    rows = read_rows(data_dir / "search_summary.csv")
    methods = [m for m in LABELS if any(r["method"] == m for r in rows)]
    lookup = {r["method"]: r for r in rows}
    labels = [LABELS[m] for m in methods]
    colors = ["#254e70" for _ in methods]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.1))
    for ax, field, xlabel in (
        (axes[0], "gga_candidate_count_mean", "Candidates per search"),
        (axes[1], "gga_search_time_sec_mean", "Seconds per search"),
    ):
        ax.barh(labels, [float(lookup[m][field]) for m in methods], color=colors)
        ax.invert_yaxis()
        ax.set_xlabel(xlabel)
        ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_dir / "search_cost.png", dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8.5, 4.9))
    for index, m in enumerate(methods):
        a = float(lookup[m]["gga_min_sim_initial_mean"])
        b = float(lookup[m]["gga_min_sim_best_mean"])
        ax.plot([a, b], [index, index], color="#8495a3", linewidth=2)
        ax.scatter(a, index, color="#a04b36", label="Initial" if index == 0 else None)
        ax.scatter(b, index, color="#254e70", label="Best" if index == 0 else None)
    ax.set_yticks(range(len(methods)), labels)
    ax.invert_yaxis()
    ax.axvline(0, color="gray", linewidth=0.8)
    ax.set_xlabel("Mean minimum pairwise cosine similarity")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "gradient_similarity.png", dpi=180)
    plt.close(fig)


def plot_ema(data_dir: Path, output_dir: Path) -> None:
    """Plot within-trajectory variability for V4 EMA and no-EMA."""
    rows = read_rows(data_dir / "search_summary.csv")
    methods = ["v4_noema_budget", "v4_ema_budget", "v4_beta07", "v4_beta099"]
    lookup = {r["method"]: r for r in rows}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for ax, field, label in (
        (axes[0], "gga_ema_gain", "EMA gain SD"),
        (axes[1], "gga_ema_accept_rate", "EMA acceptance-rate SD"),
    ):
        key = f"{field}_within_fold_population_std_mean"
        ax.barh(
            [LABELS[m] for m in methods],
            [float(lookup[m][key]) for m in methods],
            color="#254e70",
        )
        ax.invert_yaxis()
        ax.set_xlabel(label)
        ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_dir / "ema_stability.png", dpi=180)
    plt.close(fig)


def plot_gradient_curve(data_dir: Path, output_dir: Path) -> None:
    """Plot historical R18 rho=1e-5 gradient trajectories across 12 folds."""
    rows = read_rows(data_dir / "historical_r18_gradient_comparison_raw.csv")
    steps = defaultdict(list)
    for row in rows:
        if row["rho"] == "1e-5":
            steps[int(row["step"])].append(row)
    if sorted(steps) != list(range(100, 201, 10)):
        raise ValueError("Expected 11 historical gradient checkpoints")
    if any(len(group) != 12 for group in steps.values()):
        raise ValueError("Expected 12 seed/domain observations at each step")
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    for field, label in (
        ("erm_min_sim", "ERM"),
        ("gga_initial_min_sim", "GGA initial"),
        ("gga_best_min_sim", "GGA best"),
    ):
        values = [
            statistics.mean(float(row[field]) for row in steps[step])
            for step in sorted(steps)
        ]
        ax.plot(sorted(steps), values, marker="o", label=label)
    ax.axhline(0, color="gray", linewidth=0.8)
    ax.set_xlabel("Training checkpoint step")
    ax.set_ylabel("Mean minimum pairwise cosine similarity")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_dir / "gradient_curve.png", dpi=180)
    plt.close(fig)


def main() -> None:
    """Generate five PNG figures without training or downloading data."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "results/pacs")
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/pacs_figures"
    )
    args = parser.parse_args()
    plt.switch_backend("Agg")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plot_accuracy(args.data_dir, args.output_dir)
    plot_search(args.data_dir, args.output_dir)
    plot_ema(args.data_dir, args.output_dir)
    plot_gradient_curve(args.data_dir, args.output_dir)


if __name__ == "__main__":
    main()
