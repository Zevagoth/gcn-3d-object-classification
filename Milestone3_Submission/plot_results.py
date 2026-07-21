"""
Milestone 3 - Make all the plots from the training logs.

This script reads each `runs/<run>/log.csv` and creates:

    runs/plots/<run>_curves.png    - loss & accuracy for each run
    runs/plots/compare_lr.png      - learning-rate comparison
    runs/plots/compare_bs.png      - batch-size comparison
    runs/plots/compare_depth.png   - depth comparison
    runs/plots/best_acc_bar.png    - best test accuracy of every run

Important note about how the comparison plots work:
    Each run saves its own settings in `config.json`. To build a sweep
    plot we look at all runs whose settings match the baseline EXCEPT
    for the one we're varying. This means the baseline run shows up in
    every sweep automatically, even though we only trained it once.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt


# These are the same baseline values used in run_experiments.py.
# Any run that matches these on every key except the one we're varying
# is included in that sweep's comparison plot.
BASELINE = {
    "lr": 1e-3,
    "batch_size": 32,
    "num_gcn_layers": 3,
    "hidden_channels": 128,
    "dropout": 0.5,
    "num_points": 1024,
    "knn_k": 20,
}


def load_log(run_dir: Path):
    """Read the per-epoch metrics from one run's log.csv."""
    log_path = run_dir / "log.csv"
    epochs, train_loss, train_acc, test_loss, test_acc = [], [], [], [], []
    with log_path.open() as f:
        reader = csv.DictReader(f)
        for row in reader:
            epochs.append(int(row["epoch"]))
            train_loss.append(float(row["train_loss"]))
            train_acc.append(float(row["train_acc"]))
            test_loss.append(float(row["test_loss"]))
            test_acc.append(float(row["test_acc"]))
    return epochs, train_loss, train_acc, test_loss, test_acc


def load_config(run_dir: Path) -> dict:
    """Read a run's config.json (the settings it was trained with)."""
    cfg_path = run_dir / "config.json"
    if not cfg_path.exists():
        return {}
    return json.loads(cfg_path.read_text())


def plot_single_run(run_dir: Path, out_dir: Path) -> None:
    """Make one figure with two subplots (loss + accuracy) for one run."""
    epochs, tr_loss, tr_acc, te_loss, te_acc = load_log(run_dir)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    # left subplot: loss curves
    axes[0].plot(epochs, tr_loss, label="train", color="tab:blue")
    axes[0].plot(epochs, te_loss, label="test", color="tab:orange")
    axes[0].set_title(f"{run_dir.name} - loss")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("cross-entropy loss")
    axes[0].grid(True, linestyle="--", alpha=0.5)
    axes[0].legend()

    # right subplot: accuracy curves
    axes[1].plot(epochs, tr_acc, label="train", color="tab:blue")
    axes[1].plot(epochs, te_acc, label="test", color="tab:orange")
    axes[1].set_title(f"{run_dir.name} - accuracy")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("accuracy")
    axes[1].set_ylim(0.0, 1.0)
    axes[1].grid(True, linestyle="--", alpha=0.5)
    axes[1].legend()

    fig.tight_layout()
    out_path = out_dir / f"{run_dir.name}_curves.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {out_path}")


def runs_matching_sweep(runs_dir: Path, varying: str) -> list[Path]:
    """Find all the runs that fit a single-knob sweep on `varying`.

    A run "fits" if its config matches the baseline on every key except
    the one we're varying. The runs are returned sorted by the value of
    that key so the legend reads in a natural order.
    """
    keep_keys = [k for k in BASELINE if k != varying]
    matching: list[Path] = []
    for run_dir in sorted(p for p in runs_dir.iterdir() if p.is_dir()):
        cfg = load_config(run_dir)
        if not cfg:
            continue
        if all(cfg.get(k) == BASELINE[k] for k in keep_keys):
            matching.append(run_dir)
    matching.sort(key=lambda r: load_config(r).get(varying, 0))
    return matching


def plot_comparison(
    runs_dir: Path,
    varying: str,
    title: str,
    out_path: Path,
) -> None:
    """Plot test accuracy curves for all runs that change only one setting."""
    matching = runs_matching_sweep(runs_dir, varying)
    if not matching:
        print(f"  no runs found for sweep '{varying}', skipping.")
        return

    fig, ax = plt.subplots(figsize=(8, 5))
    for run_dir in matching:
        cfg = load_config(run_dir)
        epochs, _, _, _, te_acc = load_log(run_dir)
        value = cfg.get(varying)
        # format the legend label nicely
        if isinstance(value, float):
            label = f"{varying}={value:g}"
        else:
            label = f"{varying}={value}"
        # add "(baseline)" so the baseline run is easy to spot
        if value == BASELINE[varying]:
            label += " (baseline)"
        ax.plot(epochs, te_acc, label=label, linewidth=1.6)

    ax.set_title(title)
    ax.set_xlabel("epoch")
    ax.set_ylabel("test accuracy")
    ax.set_ylim(0.0, 1.0)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {out_path}")


def plot_best_acc_bar(runs_dir: Path, out_path: Path) -> None:
    """Bar chart showing the best test accuracy of every run."""
    rows = []
    for run_dir in sorted(p for p in runs_dir.iterdir() if p.is_dir()):
        summary_file = run_dir / "summary.json"
        if not summary_file.exists():
            continue
        data = json.loads(summary_file.read_text())
        rows.append((run_dir.name, float(data.get("best_test_acc", 0.0))))

    if not rows:
        print("  no summary.json files found, skipping bar chart.")
        return

    # sort runs from worst to best so the chart reads bottom-up
    rows.sort(key=lambda r: r[1])
    names = [r[0] for r in rows]
    accs = [r[1] for r in rows]

    fig, ax = plt.subplots(figsize=(10, max(4, 0.35 * len(rows) + 1)))
    bars = ax.barh(names, accs, color="teal")
    ax.set_xlim(0.0, 1.0)
    ax.set_xlabel("best test accuracy")
    ax.set_title("Milestone 3 - best test accuracy per run")
    ax.grid(True, axis="x", linestyle="--", alpha=0.5)
    # write the exact number next to each bar
    for bar, acc in zip(bars, accs):
        ax.text(
            bar.get_width() + 0.005,
            bar.get_y() + bar.get_height() / 2.0,
            f"{acc:.3f}",
            va="center",
            fontsize=9,
        )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {out_path}")


def main() -> None:
    p = argparse.ArgumentParser(description="Plot Milestone 3 training results.")
    p.add_argument("--runs-dir", default="runs")
    args = p.parse_args()

    runs_dir = Path(args.runs_dir)
    if not runs_dir.exists():
        raise SystemExit(f"runs dir not found: {runs_dir}")

    plots_dir = runs_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    # 1) per-run curves
    print("Per-run curves:")
    for run_dir in sorted(p for p in runs_dir.iterdir() if p.is_dir() and (p / "log.csv").exists()):
        plot_single_run(run_dir, plots_dir)

    # 2) comparison plots (one per sweep)
    print("Comparison plots:")
    plot_comparison(runs_dir, "lr", "Learning rate sweep (batch=32, depth=3)", plots_dir / "compare_lr.png")
    plot_comparison(runs_dir, "batch_size", "Batch size sweep (lr=1e-3, depth=3)", plots_dir / "compare_bs.png")
    plot_comparison(runs_dir, "num_gcn_layers", "Depth sweep (lr=1e-3, batch=32)", plots_dir / "compare_depth.png")

    # 3) overall summary bar chart
    print("Best-accuracy bar chart:")
    plot_best_acc_bar(runs_dir, plots_dir / "best_acc_bar.png")

    print(f"\nAll plots saved to: {plots_dir}")


if __name__ == "__main__":
    main()
