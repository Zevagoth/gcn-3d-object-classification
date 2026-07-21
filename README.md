# 3D Point-Cloud Classification using Graph Convolutional Networks (GCN)

An end-to-end Computer Vision & Deep Learning project implementing a **Graph Convolutional Network (GCN)** in PyTorch Geometric for 3D point-cloud classification on the **ModelNet10** dataset (10 object categories).

Achieved **88.7% test accuracy** through systematic hyperparameter optimization across learning rates, batch sizes, and network depth.

---

## 🌟 Key Features

- **Graph Construction**: Constructs k-Nearest Neighbor ($k=20$) graph representations from 3D point cloud coordinates.
- **Dynamic GCN Architecture**: Variable-depth Graph Convolutional layers using PyTorch Geometric (`GCNConv`), global mean pooling, and MLP classification head.
- **Hyperparameter Sweeps**: Automated experiment tracking across:
  - **Learning Rates**: `1e-2`, `1e-3`, `5e-4`, `1e-4`
  - **Batch Sizes**: `16`, `32`, `64`
  - **Network Depth**: `2`, `3`, `4`, `5` GCN layers
- **Evaluation & Diagnostics**: Automated confusion matrix generation, per-class accuracy reporting, and training curve visualization.

---

## 📁 Repository Structure

```
.
├── data.py              # ModelNet10 loader & k-NN graph builder
├── model.py             # GCN3DClassifier PyTorch model architecture
├── train.py             # Single training run with CSV logging & checkpointing
├── run_experiments.py   # Automated execution of hyperparameter sweep suite
├── evaluate.py          # Test set evaluation & confusion matrix generation
├── plot_results.py      # Automated plotting scripts for loss/accuracy curves
├── perspective_projection.py # Perspective projection utility functions
├── pyproject.toml       # Environment configuration & dependencies
└── Milestone3_Report.md # Full technical report with results and analysis
```

---

## 🚀 Getting Started

### Prerequisites
- Python 3.10+
- PyTorch 2.x
- PyTorch Geometric (`torch-geometric`)

### Installation & Setup

```bash
# Clone repository
git clone git@github.com:Zevagoth/gcn-3d-object-classification.git
cd gcn-3d-object-classification

# Install dependencies (using uv or pip)
pip install torch torch-geometric pandas matplotlib seaborn scikit-learn
```

---

## ⚡ Usage

```bash
# 1. Download ModelNet10 & verify data pipeline
python data.py

# 2. Train baseline GCN model
python train.py --run-name baseline --epochs 80

# 3. Run full hyperparameter sweep suite
python run_experiments.py --epochs 80

# 4. Evaluate best trained model
python evaluate.py --run-dir runs/baseline

# 5. Generate performance plots & comparisons
python plot_results.py
```

---

## 📊 Results Summary

| Experiment | Best Test Accuracy | Best Epoch | Parameters |
| :--- | :---: | :---: | :---: |
| **Baseline (lr=1e-3, bs=32, depth=3)** | **88.7%** | 68 | ~125K |
| **LR 5e-4 Sweep** | 87.4% | 72 | ~125K |
| **Depth 4 Sweep** | 86.9% | 65 | ~168K |

---

## 👤 Author

**Hisham Jawarneh**  
- Bachelor of Science in Data Science & Artificial Intelligence, Hashemite University  
- GitHub: [@Zevagoth](https://github.com/Zevagoth)  
- LinkedIn: [Hisham Jawarneh](https://www.linkedin.com/in/hisham-jawarneh-983670364/)
