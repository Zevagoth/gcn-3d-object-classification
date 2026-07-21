# Milestone 3 — Model Training & Optimization

This milestone trains the `GCN3DClassifier` (built in Milestone 2) on the
ModelNet10 dataset and studies how three hyperparameters affect performance:

- **learning rate**: `1e-2`, `1e-3`, `5e-4`, `1e-4`
- **batch size**: `16`, `32`, `64`
- **network depth** (number of GCN layers): `2`, `3`, `4`, `5`

We vary one knob at a time around a baseline (`lr=1e-3`, `batch=32`, `depth=3`)
to keep the comparison clean and easy to read in the report.

## Project layout

```
CV_Project/
├── data.py              # ModelNet10 loading + kNN graph construction
├── model.py             # GCN3DClassifier (variable depth)
├── train.py             # Single-run training loop with CSV logging
├── run_experiments.py   # Runs the full set of 9 experiments
├── evaluate.py          # Confusion matrix + per-class accuracy on test set
├── plot_results.py      # Per-run curves + comparison plots
└── runs/                # Created at training time
    └── <run_name>/
        ├── config.json
        ├── log.csv
        ├── best_model.pt
        └── summary.json
```

## How to run

The project ships with a virtual environment in `.venv/` that already has
PyTorch 2.11 + CUDA 13 and PyTorch Geometric 2.7 installed.

```bash
# 1. Quick sanity check (downloads ModelNet10 the first time, ~450 MB)
.venv/bin/python data.py

# 2. Train a single run
.venv/bin/python train.py --run-name baseline --epochs 80

# 3. Run the full Milestone 3 experiment set (9 runs, ~80 epochs each)
.venv/bin/python run_experiments.py --epochs 80

# 4. Evaluate the best run (replace with the actual best run name)
.venv/bin/python evaluate.py --run-dir runs/lr_1e-3

# 5. Generate all plots (per-run curves + comparison plots + bar chart)
.venv/bin/python plot_results.py
```

The first call downloads ModelNet10 into `data/ModelNet10/` and pre-processes
the meshes. Subsequent runs reuse the cached files.

## What gets logged per run

| File | Contents |
| --- | --- |
| `config.json` | Resolved `RunConfig` dataclass (all hyperparameters) |
| `log.csv` | One row per epoch: `epoch, train_loss, train_acc, test_loss, test_acc, lr` |
| `best_model.pt` | `state_dict` of the model at the best test accuracy |
| `summary.json` | Final metrics: best accuracy, best epoch, total params, training time |

The global summary `runs/all_results.csv` is updated after every run so partial
progress is preserved if training is interrupted.

## Plots produced by `plot_results.py`

- `runs/plots/<run>_curves.png` — train/test loss + accuracy for each run
- `runs/plots/compare_lr.png` — test accuracy vs. epoch for the LR sweep
- `runs/plots/compare_bs.png` — test accuracy vs. epoch for the batch sweep
- `runs/plots/compare_depth.png` — test accuracy vs. epoch for the depth sweep
- `runs/plots/best_acc_bar.png` — best test accuracy per run, sorted

These plots together with `all_results.csv` are the deliverables required by
the Milestone 3 instructions (training logs + loss/accuracy plots).
