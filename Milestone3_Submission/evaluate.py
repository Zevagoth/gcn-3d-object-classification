"""
Milestone 3 - Evaluate a trained model on the test set.

This script loads a saved model from `runs/<run_name>/best_model.pt`,
runs it on the ModelNet10 test set, and saves:

    * overall test accuracy (printed to the screen)
    * per-class accuracy (CSV)
    * confusion matrix (image)

It's separate from training so we can re-evaluate any model later
without having to retrain it.

Usage:
    python evaluate.py --run-dir runs/depth_4
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from data import MODELNET10_CLASSES, get_loaders
from model import GCN3DClassifier


@torch.no_grad()
def collect_predictions(model, loader, device):
    """Run the model on the whole test set and collect its predictions."""
    model.eval()
    all_preds, all_labels = [], []
    for batch in loader:
        batch = batch.to(device)
        out = model(batch.x, batch.edge_index, batch.batch)
        # the predicted class is the one with the highest score
        all_preds.append(out.argmax(dim=1).cpu())
        all_labels.append(batch.y.cpu())
    return torch.cat(all_preds).numpy(), torch.cat(all_labels).numpy()


def confusion_matrix(preds: np.ndarray, labels: np.ndarray, num_classes: int) -> np.ndarray:
    """Build a confusion matrix where rows are the true class and columns
    are the predicted class. cm[i, j] = how many times class i was
    predicted as class j."""
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for p, t in zip(preds, labels):
        cm[t, p] += 1
    return cm


def plot_confusion_matrix(cm: np.ndarray, class_names: list[str], out_path: Path) -> None:
    """Draw and save the confusion matrix as a heat map."""
    # Normalize each row so each row sums to 1 (easier to read).
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True).clip(min=1)

    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title("Confusion matrix (row-normalized)")

    # Write the value of each cell on top of it.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            value = cm_norm[i, j]
            # use white text on dark cells, black text on light cells
            color = "white" if value > 0.5 else "black"
            ax.text(j, i, f"{value:.2f}", ha="center", va="center",
                    color=color, fontsize=8)

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate a trained run.")
    p.add_argument("--run-dir", required=True, help="Path to runs/<run_name>")
    p.add_argument("--data-root", default="data/ModelNet10")
    args = p.parse_args()

    run_dir = Path(args.run_dir)
    # Read the same settings that were used to train this run.
    cfg = json.loads((run_dir / "config.json").read_text())

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Build only the test loader (we don't need the train loader to evaluate).
    _, test_loader = get_loaders(
        root=args.data_root,
        num_points=cfg["num_points"],
        k=cfg["knn_k"],
        batch_size=cfg["batch_size"],
        num_workers=cfg.get("num_workers", 2),
    )

    # Build the same model we trained, then load its saved weights.
    model = GCN3DClassifier(
        in_channels=3,
        hidden_channels=cfg["hidden_channels"],
        num_classes=10,
        num_gcn_layers=cfg["num_gcn_layers"],
        dropout=cfg["dropout"],
    ).to(device)
    model.load_state_dict(
        torch.load(run_dir / "best_model.pt", map_location=device, weights_only=True)
    )

    # Run the model on the test set.
    preds, labels = collect_predictions(model, test_loader, device)
    overall = float((preds == labels).mean())
    print(f"Overall test accuracy: {overall:.4f}")

    num_classes = len(MODELNET10_CLASSES)
    cm = confusion_matrix(preds, labels, num_classes=num_classes)

    # Save per-class accuracy as a CSV.
    per_class_path = run_dir / "per_class_accuracy.csv"
    with per_class_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["class", "support", "correct", "accuracy"])
        for idx, name in enumerate(MODELNET10_CLASSES):
            support = int(cm[idx].sum())     # how many test samples have this class
            correct = int(cm[idx, idx])      # how many we got right
            acc = correct / support if support else 0.0
            writer.writerow([name, support, correct, f"{acc:.6f}"])
    print(f"Per-class accuracy written to: {per_class_path}")

    # Save the confusion matrix image.
    cm_path = run_dir / "confusion_matrix.png"
    plot_confusion_matrix(cm, MODELNET10_CLASSES, cm_path)
    print(f"Confusion matrix plot written to: {cm_path}")


if __name__ == "__main__":
    main()
