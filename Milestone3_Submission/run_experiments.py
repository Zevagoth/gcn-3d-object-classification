"""
Milestone 3 - Run all the hyperparameter experiments.

For Milestone 3 the assignment asked us to try different values of:
    * learning rate
    * batch size
    * number of GCN layers (depth)

I picked a baseline (lr=1e-3, batch=32, depth=3) and changed one
setting at a time. This way each comparison is fair: only one thing
changes between runs. (A full grid would be 4*3*4 = 48 runs which is
too much and would also be hard to read in a chart.)

After every run finishes we update `runs/all_results.csv` so even if
something crashes we keep the results we already have.

Once all runs are done you can plot everything with `plot_results.py`.
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, replace
from pathlib import Path

from train import RunConfig, train_one_run


# Baseline settings - every experiment starts from this and changes ONE thing.
BASELINE = RunConfig(
    hidden_channels=128,
    num_gcn_layers=3,
    dropout=0.5,
    num_points=1024,
    knn_k=20,
    lr=1e-3,
    batch_size=32,
    weight_decay=1e-4,
    epochs=80,
    seed=42,
)


def build_experiment_list(epochs: int) -> list[RunConfig]:
    """Build the list of all the experiments we want to run."""
    base = replace(BASELINE, epochs=epochs)
    runs: list[RunConfig] = []

    # 1) Learning rate sweep (batch=32, depth=3 stay at baseline)
    for lr in (1e-2, 1e-3, 5e-4, 1e-4):
        runs.append(
            replace(
                base,
                lr=lr,
                run_name=f"lr_{lr:.0e}".replace("e-0", "e-"),
            )
        )

    # 2) Batch size sweep (lr=1e-3, depth=3 stay at baseline)
    for bs in (16, 32, 64):
        runs.append(replace(base, batch_size=bs, run_name=f"bs_{bs}"))

    # 3) Depth sweep (lr=1e-3, batch=32 stay at baseline)
    for depth in (2, 3, 4, 5):
        runs.append(
            replace(base, num_gcn_layers=depth, run_name=f"depth_{depth}")
        )

    # The baseline (lr=1e-3, bs=32, depth=3) shows up in all three sweeps
    # above, so we end up with duplicates. We only want to train it once,
    # so we remove the duplicates here.
    seen: dict[tuple, RunConfig] = {}
    deduped: list[RunConfig] = []
    for cfg in runs:
        key = (
            cfg.lr,
            cfg.batch_size,
            cfg.num_gcn_layers,
            cfg.hidden_channels,
            cfg.dropout,
        )
        if key in seen:
            continue
        seen[key] = cfg
        deduped.append(cfg)
    return deduped


def write_global_summary(runs: list[RunConfig], output_dir: Path) -> Path:
    """Write a CSV that summarizes the results of all the runs in one place."""
    summary_path = output_dir / "all_results.csv"
    fields = [
        "run_name",
        "lr",
        "batch_size",
        "num_gcn_layers",
        "hidden_channels",
        "dropout",
        "epochs",
        "best_epoch",
        "best_test_acc",
        "train_minutes",
        "total_params",
        "device",
    ]
    with summary_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for cfg in runs:
            row = {k: getattr(cfg, k) for k in fields}
            writer.writerow(row)
    return summary_path


def main() -> None:
    p = argparse.ArgumentParser(description="Run Milestone 3 experiments.")
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--output-dir", default="runs")
    p.add_argument(
        "--only",
        default=None,
        help="If given, only run these experiments (comma-separated names).",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Just print the planned experiments without training.",
    )
    args = p.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    experiments = build_experiment_list(epochs=args.epochs)
    if args.only:
        wanted = {n.strip() for n in args.only.split(",") if n.strip()}
        experiments = [e for e in experiments if e.run_name in wanted]

    # Print the plan first so we know what we're about to run.
    print(f"Planned experiments ({len(experiments)}):")
    for cfg in experiments:
        print(
            f"  - {cfg.run_name:<14} "
            f"lr={cfg.lr:<8g} bs={cfg.batch_size:<3d} "
            f"depth={cfg.num_gcn_layers} epochs={cfg.epochs}"
        )

    if args.dry_run:
        return

    # Run each experiment one by one and save results after each.
    completed: list[RunConfig] = []
    for cfg in experiments:
        cfg.output_dir = str(output_dir)
        try:
            done = train_one_run(cfg)
        except Exception as exc:
            # Don't lose the others if one run fails for some reason.
            print(f"!! run {cfg.run_name} failed: {exc}")
            continue
        completed.append(done)
        # Update the global summary after every run so we don't lose
        # progress if the script gets stopped halfway through.
        write_global_summary(completed, output_dir)

    summary_path = write_global_summary(completed, output_dir)
    print(f"\nGlobal summary written to: {summary_path}")
    if completed:
        best = max(completed, key=lambda c: c.best_test_acc)
        print(
            f"Best run overall: {best.run_name}  "
            f"test_acc={best.best_test_acc:.4f}  @ epoch {best.best_epoch}"
        )


if __name__ == "__main__":
    main()
