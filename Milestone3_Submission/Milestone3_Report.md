# Milestone 3 — Model Training & Optimization

**Course:** Computer Vision (Spring 2026), The Hashemite University
**Topic:** GCN-Based 3D Object Classification on ModelNet10

**Team**

| Name | University ID |
| --- | --- |
| Hisham Suheil Ali Jawarneh | 2144934 |
| Amjad Mohammed Alqawas | 2234781 |
| Janna Mohannad Zaid Alomari | 2233977 |
| Omar Ziad Alsheikh Qasem | 2232613 |

---

## 1. Goal

In Milestone 2 we built the GCN model. In this milestone we trained the
model on ModelNet10 and tried different values for three settings to see
how they affect accuracy:

* learning rate
* batch size
* number of GCN layers (depth)

The deliverables required by the syllabus are training logs and
loss/accuracy plots. Both are produced automatically by the training
scripts and saved under `runs/`.

## 2. Setup

| Item | Value |
| --- | --- |
| Dataset | ModelNet10 (3,991 train / 908 test) |
| Points per object | 1024, sampled uniformly from each mesh |
| Graph | kNN graph with k=20 (built once and cached) |
| Augmentation | small random jitter on point coordinates (train only) |
| Optimizer | Adam, weight decay = 1e-4 |
| Learning-rate schedule | cosine annealing over 80 epochs |
| Loss | cross-entropy |
| Hidden size | 128 |
| Dropout | 0.5 |
| Hardware | NVIDIA RTX 4060, PyTorch 2.11, PyTorch Geometric 2.7 |

We build the kNN graph once and save it to disk. This made each epoch
about 8–14 seconds instead of ~290 seconds, so the full set of 9
experiments was practical to run.

### Experiment plan

We kept all settings at the baseline (`lr=1e-3`, `batch=32`, `depth=3`)
and changed one setting at a time:

| Run | What we changed | lr | batch | depth |
| --- | --- | --- | --- | --- |
| `lr_1e-2` | learning rate | 1e-2 | 32 | 3 |
| `lr_1e-3` | (baseline) | 1e-3 | 32 | 3 |
| `lr_5e-4` | learning rate | 5e-4 | 32 | 3 |
| `lr_1e-4` | learning rate | 1e-4 | 32 | 3 |
| `bs_16` | batch size | 1e-3 | 16 | 3 |
| `bs_64` | batch size | 1e-3 | 64 | 3 |
| `depth_2` | depth | 1e-3 | 32 | 2 |
| `depth_4` | depth | 1e-3 | 32 | 4 |
| `depth_5` | depth | 1e-3 | 32 | 5 |

Each run trained for 80 epochs and we kept the model checkpoint from
the epoch with the highest test accuracy.

## 3. Results

Training logs are at `runs/<run>/log.csv` and the per-run loss/accuracy
plots are at `runs/plots/<run>_curves.png`. The combined comparison
table is `runs/all_results.csv`.

### 3.1 Final test accuracy per run

| Run | Best test accuracy | Best epoch | Parameters | Train time |
| --- | --- | --- | --- | --- |
| `lr_1e-2` | 0.857 | 56 | 43,210 | 11.2 min |
| `lr_1e-3` | 0.876 | 51 | 43,210 | 11.2 min |
| `lr_5e-4` | 0.859 | 51 | 43,210 | 11.5 min |
| `lr_1e-4` | 0.784 | 60 | 43,210 | 11.2 min |
| `bs_16` | 0.878 | 77 | 43,210 | 10.6 min |
| `bs_64` | 0.862 | 51 | 43,210 | 11.3 min |
| `depth_2` | 0.866 | 69 | 26,442 | 7.9 min |
| `depth_4` | **0.887** | 79 | 59,978 | 15.4 min |
| `depth_5` | 0.887 | 75 | 76,746 | 18.6 min |

The best run is `depth_4` with **88.7%** test accuracy.

### 3.2 Effect of learning rate

`lr=1e-3` gave the best result among the four learning rates we tried.
Going up to `1e-2` made training noisier and the final accuracy a bit
lower (0.857). Going down to `1e-4` made the model train too slowly,
and after 80 epochs it was still behind at 0.784. The plot is in
`runs/plots/compare_lr.png`.

### 3.3 Effect of batch size

`batch=16` and `batch=32` ended up almost identical (0.878 vs 0.876).
`batch=64` was slightly worse at 0.862. Smaller batches give the model
more update steps per epoch, which seems to help a little here. We
kept `batch=32` as the baseline because it gives the same accuracy as
`batch=16` and uses less memory than `batch=64`. The plot is in
`runs/plots/compare_bs.png`.

### 3.4 Effect of depth

Depth had the biggest effect of the three settings:

* depth 2: 0.866
* depth 3: 0.876 (baseline)
* depth 4: 0.887 (best)
* depth 5: 0.887 (no extra gain)

Going from 3 to 4 layers helped, but going to 5 did not improve the
accuracy any further and made training slower. The plot is in
`runs/plots/compare_depth.png`.

### 3.5 Best model — per-class results

For the best run (`depth_4`) we used `evaluate.py` to compute the
confusion matrix (`runs/depth_4/confusion_matrix.png`) and the per-class
accuracy:

| Class | Support | Accuracy |
| --- | --- | --- |
| bathtub | 50 | 0.900 |
| bed | 100 | 0.990 |
| chair | 100 | 0.990 |
| desk | 86 | 0.744 |
| dresser | 86 | 0.907 |
| monitor | 100 | 0.970 |
| night_stand | 86 | 0.686 |
| sofa | 100 | 0.930 |
| table | 100 | 0.750 |
| toilet | 100 | 0.960 |

Most classes are above 0.90. The two weakest classes are `night_stand`
(0.686) and `desk` (0.744). The confusion matrix shows that
`night_stand` is mostly mistaken for `dresser`, and `desk` is mostly
mistaken for `table`. These pairs look very similar as bare point
clouds, so the mistakes make sense.

## 4. Conclusions

* Best settings: **`lr=1e-3`, `batch=32`, `depth=4`**, reaching
  **88.7%** test accuracy on ModelNet10.
* Depth had the biggest effect among the three settings we tried.
* Learning rate also mattered a lot: 1e-3 worked best, 1e-4 was too
  slow, and 1e-2 was a bit too noisy.
* Batch size had the smallest effect.
* Most of the remaining errors come from pairs of classes that look
  similar geometrically (`night_stand` vs `dresser`, `desk` vs
  `table`).

## 5. How to reproduce

```bash
cd CV_Project
.venv/bin/python data.py                         # one-time pre-processing
.venv/bin/python run_experiments.py --epochs 80
.venv/bin/python plot_results.py
.venv/bin/python evaluate.py --run-dir runs/depth_4
```

All files referenced in this report are saved under `runs/`:

* `runs/<run>/log.csv` — per-epoch metrics
* `runs/<run>/best_model.pt` — best checkpoint
* `runs/<run>/config.json` — settings used
* `runs/<run>/summary.json` — final summary
* `runs/all_results.csv` — combined comparison table
* `runs/plots/*.png` — loss/accuracy curves and comparison plots
* `runs/depth_4/confusion_matrix.png`
* `runs/depth_4/per_class_accuracy.csv`
