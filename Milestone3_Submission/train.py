"""
Milestone 3 - Training loop.

This file does the actual training: it loads the data, builds the model,
trains it for a number of epochs, and writes a CSV log with the metrics.

It can be used in two ways:
    1) From the command line for a single run:
         python train.py --epochs 80 --lr 1e-3
    2) Imported as a function in `run_experiments.py` to run many
       configurations one after the other.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import torch
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR

from data import get_loaders
from model import GCN3DClassifier


# ---------------------------------------------------------------------------
# Run configuration
# ---------------------------------------------------------------------------


@dataclass
class RunConfig:
    """All the settings for one training run, kept in one place."""

    # Model settings
    hidden_channels: int = 128
    num_gcn_layers: int = 3
    dropout: float = 0.5

    # Data settings
    num_points: int = 1024
    knn_k: int = 20
    data_root: str = "data/ModelNet10"

    # Training settings
    lr: float = 1e-3
    batch_size: int = 32
    weight_decay: float = 1e-4
    epochs: int = 80
    seed: int = 42
    num_workers: int = 2

    # Where to save things
    run_name: str = "default"
    output_dir: str = "runs"

    # These get filled in after the run finishes
    device: str = ""
    total_params: int = 0
    best_test_acc: float = 0.0
    best_epoch: int = 0
    train_minutes: float = 0.0
    extras: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def set_seed(seed: int) -> None:
    """Try to make runs reproducible (some PyG ops are not 100% deterministic)."""
    import random
    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pick_device() -> torch.device:
    """Use the GPU if it's available, otherwise the CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def count_params(model: torch.nn.Module) -> int:
    """Count how many parameters the model has."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# One epoch of training and one epoch of evaluation
# ---------------------------------------------------------------------------


def train_one_epoch(model, loader, optimizer, criterion, device):
    """Train the model for one full pass over the training set."""
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    for batch in loader:
        batch = batch.to(device, non_blocking=True)
        # the standard training loop: zero grads -> forward -> loss -> backward -> step
        optimizer.zero_grad()
        out = model(batch.x, batch.edge_index, batch.batch)
        loss = criterion(out, batch.y)
        loss.backward()
        optimizer.step()

        # keep track of running loss and accuracy
        bs = batch.y.size(0)
        total_loss += loss.item() * bs
        total_correct += (out.argmax(dim=1) == batch.y).sum().item()
        total_samples += bs
    return total_loss / total_samples, total_correct / total_samples


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    """Run the model on the test set without updating weights."""
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    for batch in loader:
        batch = batch.to(device, non_blocking=True)
        out = model(batch.x, batch.edge_index, batch.batch)
        loss = criterion(out, batch.y)

        bs = batch.y.size(0)
        total_loss += loss.item() * bs
        total_correct += (out.argmax(dim=1) == batch.y).sum().item()
        total_samples += bs
    return total_loss / total_samples, total_correct / total_samples


# ---------------------------------------------------------------------------
# The full training run
# ---------------------------------------------------------------------------


def train_one_run(cfg: RunConfig) -> RunConfig:
    """Train a model with one configuration.

    What this writes inside `<output_dir>/<run_name>/`:
        config.json    - the settings we used
        log.csv        - one row per epoch with all the metrics
        best_model.pt  - the best model weights (chosen by test accuracy)
        summary.json   - the final summary

    It returns the same `cfg` after filling in best_test_acc, best_epoch,
    train_minutes, total_params and device.
    """

    set_seed(cfg.seed)
    device = pick_device()
    cfg.device = str(device)

    # Where we will save everything for this run.
    run_dir = Path(cfg.output_dir) / cfg.run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    # Build the data loaders.
    train_loader, test_loader = get_loaders(
        root=cfg.data_root,
        num_points=cfg.num_points,
        k=cfg.knn_k,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
    )

    # Build the model.
    model = GCN3DClassifier(
        in_channels=3,
        hidden_channels=cfg.hidden_channels,
        num_classes=10,
        num_gcn_layers=cfg.num_gcn_layers,
        dropout=cfg.dropout,
    ).to(device)
    cfg.total_params = count_params(model)

    # Optimizer (Adam) and learning rate schedule (cosine annealing).
    optimizer = Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    criterion = torch.nn.CrossEntropyLoss()

    # Make a CSV log file with a header row.
    log_path = run_dir / "log.csv"
    with log_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["epoch", "train_loss", "train_acc", "test_loss", "test_acc", "lr"]
        )

    # Save the config now so we know what's running even if it crashes later.
    (run_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2))

    best_test_acc = 0.0
    best_epoch = 0
    t_start = time.time()

    # Main training loop.
    for epoch in range(1, cfg.epochs + 1):
        t_epoch = time.time()

        # one epoch of training and one of evaluation
        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, criterion, device
        )
        test_loss, test_acc = evaluate(model, test_loader, criterion, device)
        cur_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()

        # write this epoch to the log right away (so we don't lose it if it crashes)
        with log_path.open("a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    epoch,
                    f"{train_loss:.6f}",
                    f"{train_acc:.6f}",
                    f"{test_loss:.6f}",
                    f"{test_acc:.6f}",
                    f"{cur_lr:.6e}",
                ]
            )

        # if this is the best model so far, save it
        improved = test_acc > best_test_acc
        if improved:
            best_test_acc = test_acc
            best_epoch = epoch
            torch.save(model.state_dict(), run_dir / "best_model.pt")

        print(
            f"[{cfg.run_name}] epoch {epoch:03d}/{cfg.epochs} "
            f"| train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
            f"| test_loss={test_loss:.4f} test_acc={test_acc:.4f} "
            f"| lr={cur_lr:.2e} | {time.time() - t_epoch:.1f}s"
            + ("  *best*" if improved else "")
        )

    # Save the final summary.
    cfg.best_test_acc = best_test_acc
    cfg.best_epoch = best_epoch
    cfg.train_minutes = (time.time() - t_start) / 60.0

    summary = {
        "run_name": cfg.run_name,
        "best_test_acc": cfg.best_test_acc,
        "best_epoch": cfg.best_epoch,
        "epochs": cfg.epochs,
        "train_minutes": cfg.train_minutes,
        "total_params": cfg.total_params,
        "device": cfg.device,
        "config": asdict(cfg),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    print(
        f"[{cfg.run_name}] DONE  best_test_acc={best_test_acc:.4f} "
        f"@ epoch {best_epoch}  ({cfg.train_minutes:.1f} min)"
    )
    return cfg


# ---------------------------------------------------------------------------
# Command-line interface
# ---------------------------------------------------------------------------


def parse_args() -> RunConfig:
    """Read the command-line arguments and turn them into a RunConfig."""
    p = argparse.ArgumentParser(description="Train GCN3DClassifier on ModelNet10.")
    p.add_argument("--run-name", default="default")
    p.add_argument("--output-dir", default="runs")

    p.add_argument("--hidden-channels", type=int, default=128)
    p.add_argument("--num-gcn-layers", type=int, default=3)
    p.add_argument("--dropout", type=float, default=0.5)

    p.add_argument("--num-points", type=int, default=1024)
    p.add_argument("--knn-k", type=int, default=20)
    p.add_argument("--data-root", default="data/ModelNet10")

    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-workers", type=int, default=2)

    args = p.parse_args()
    return RunConfig(
        run_name=args.run_name,
        output_dir=args.output_dir,
        hidden_channels=args.hidden_channels,
        num_gcn_layers=args.num_gcn_layers,
        dropout=args.dropout,
        num_points=args.num_points,
        knn_k=args.knn_k,
        data_root=args.data_root,
        lr=args.lr,
        batch_size=args.batch_size,
        weight_decay=args.weight_decay,
        epochs=args.epochs,
        seed=args.seed,
        num_workers=args.num_workers,
    )


if __name__ == "__main__":
    cfg = parse_args()
    train_one_run(cfg)
