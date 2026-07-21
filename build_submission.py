"""
Package everything required for the Milestone 3 submission into a single
ZIP file. We only include:
    * the report (DOCX + MD)
    * the source code used in Milestone 3
    * the training logs (CSV per run + global summary)
    * the loss/accuracy plots
    * the best model checkpoint and its evaluation artifacts

We deliberately exclude:
    * the raw ModelNet10 dataset (450+ MB, can be re-downloaded)
    * the .venv folder
    * Assignment 1 files (different deliverable)
"""

from __future__ import annotations

import zipfile
from pathlib import Path

PROJECT = Path(__file__).resolve().parent
OUTPUT = PROJECT / "Milestone3_Submission.zip"


def files_to_include() -> list[Path]:
    items: list[Path] = []

    # Report
    items += [
        PROJECT / "Milestone3_Report.docx",
        PROJECT / "Milestone3_Report.md",
        PROJECT / "README_milestone3.md",
    ]

    # Code
    items += [
        PROJECT / "data.py",
        PROJECT / "model.py",
        PROJECT / "train.py",
        PROJECT / "run_experiments.py",
        PROJECT / "evaluate.py",
        PROJECT / "plot_results.py",
        PROJECT / "build_report_docx.py",
        PROJECT / "pyproject.toml",
    ]

    # Training logs and per-run artifacts
    runs_dir = PROJECT / "runs"
    items.append(runs_dir / "all_results.csv")

    # Each run: CSV log, config, summary, best checkpoint
    for run_dir in sorted(p for p in runs_dir.iterdir() if p.is_dir() and p.name != "plots"):
        for fname in ("log.csv", "config.json", "summary.json", "best_model.pt"):
            f = run_dir / fname
            if f.exists():
                items.append(f)

    # Per-run loss/accuracy plots and comparison plots
    plots_dir = runs_dir / "plots"
    if plots_dir.exists():
        for f in sorted(plots_dir.iterdir()):
            if f.is_file():
                items.append(f)

    # Best run extras (confusion matrix + per-class accuracy)
    depth4_dir = runs_dir / "depth_4"
    for fname in ("confusion_matrix.png", "per_class_accuracy.csv"):
        f = depth4_dir / fname
        if f.exists():
            items.append(f)

    return items


def main() -> None:
    items = files_to_include()
    missing = [p for p in items if not p.exists()]
    if missing:
        print("Missing files (skipped):")
        for m in missing:
            print(f"  - {m.relative_to(PROJECT)}")

    items = [p for p in items if p.exists()]

    with zipfile.ZipFile(OUTPUT, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in items:
            arcname = "Milestone3_Submission" / path.relative_to(PROJECT)
            zf.write(path, arcname=str(arcname))

    size_mb = OUTPUT.stat().st_size / (1024 * 1024)
    print(f"\nWrote {OUTPUT.name}  ({size_mb:.1f} MB, {len(items)} files)")


if __name__ == "__main__":
    main()
