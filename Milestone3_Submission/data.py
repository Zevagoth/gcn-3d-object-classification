"""
Milestone 3 - Loading ModelNet10 and turning each object into a graph.

Steps for one object:
    1) sample 1024 points from the 3D mesh (so all objects have the same size)
    2) normalize the points to fit inside a unit sphere
    3) (training only) add a tiny random shake to the points (data augmentation)
    4) build a kNN graph (k=20) so we can feed it to a GCN

We tried to use PyG's built-in KNNGraph but it needs the `torch-cluster`
C++ extension, and that one doesn't have a ready wheel for our PyTorch
2.11 + CUDA 13. So I wrote my own kNN using plain PyTorch ops below
(it works on the GPU and is fast enough for 1024 points).
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch_geometric.transforms as T
from torch_geometric.data import Data
from torch_geometric.datasets import ModelNet
from torch_geometric.loader import DataLoader


# ModelNet10 classes (in alphabetical order, same order PyG uses for labels)
MODELNET10_CLASSES = [
    "bathtub",
    "bed",
    "chair",
    "desk",
    "dresser",
    "monitor",
    "night_stand",
    "sofa",
    "table",
    "toilet",
]


class PurePyTorchKNNGraph(T.BaseTransform):
    """My own kNN graph (no torch-cluster needed).

    For every point we connect it to its k closest points (not including
    itself). Then we make the graph undirected because GCNConv expects that.
    """

    def __init__(self, k: int = 20):
        self.k = k

    def forward(self, data: Data) -> Data:
        pos = data.pos if data.pos is not None else data.x
        N = pos.size(0)
        k = min(self.k, N - 1)

        # distance from every point to every other point
        dist = torch.cdist(pos, pos, p=2)
        # we don't want a point to be its own neighbour
        dist.fill_diagonal_(float("inf"))

        # take the k nearest for each point
        _, neighbour_idx = torch.topk(dist, k=k, dim=1, largest=False)

        # turn the neighbour list into an edge_index of shape (2, N*k)
        row = torch.arange(N, device=pos.device).unsqueeze(1).expand(-1, k)
        edge_index = torch.stack(
            [row.reshape(-1), neighbour_idx.reshape(-1)], dim=0
        )

        # make it undirected (add the reverse edge), then remove duplicates
        edge_index = torch.cat([edge_index, edge_index.flip(0)], dim=1)
        edge_index = torch.unique(edge_index, dim=1)

        data.edge_index = edge_index
        # the GCN model uses `x` as features, so copy the points into x
        if data.x is None:
            data.x = pos
        return data


class CopyPosToX(T.BaseTransform):
    """After we jitter the points, copy them into `x` so the model sees them."""

    def forward(self, data: Data) -> Data:
        if data.pos is not None:
            data.x = data.pos
        return data


def _cache_root(base: str | Path, num_points: int, k: int) -> str:
    """Use a separate cache folder for each (num_points, k) combination
    so they don't overwrite each other if we change one of them later."""
    return str(Path(base).parent / f"{Path(base).name}_p{num_points}_k{k}")


def build_pre_transform(num_points: int, k: int):
    """The slow stuff. Runs once per object and PyG saves it to disk."""
    return T.Compose(
        [
            T.SamplePoints(num=num_points),
            T.NormalizeScale(),
            PurePyTorchKNNGraph(k=k),
        ]
    )


def build_transform(train: bool):
    """The light stuff that runs every epoch (only jitter for training)."""
    ops: list[T.BaseTransform] = []
    if train:
        ops.append(T.RandomJitter(0.01))
    ops.append(CopyPosToX())
    return T.Compose(ops)


def get_datasets(
    root: str | Path = "data/ModelNet10",
    num_points: int = 1024,
    k: int = 20,
):
    """Returns the train and test ModelNet10 datasets."""
    cache_root = _cache_root(root, num_points, k)
    pre_transform = build_pre_transform(num_points=num_points, k=k)

    train_dataset = ModelNet(
        root=cache_root,
        name="10",
        train=True,
        transform=build_transform(train=True),
        pre_transform=pre_transform,
    )
    test_dataset = ModelNet(
        root=cache_root,
        name="10",
        train=False,
        transform=build_transform(train=False),
        pre_transform=pre_transform,
    )
    return train_dataset, test_dataset


def get_loaders(
    root: str | Path = "data/ModelNet10",
    num_points: int = 1024,
    k: int = 20,
    batch_size: int = 32,
    num_workers: int = 2,
):
    """Returns the train and test DataLoaders ready for training."""
    train_ds, test_ds = get_datasets(root=root, num_points=num_points, k=k)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    return train_loader, test_loader


if __name__ == "__main__":
    # Quick test: download (if needed), grab one batch and print the shapes.
    train_loader, test_loader = get_loaders(batch_size=8, num_workers=0)
    print(f"Train graphs: {len(train_loader.dataset)}")
    print(f"Test  graphs: {len(test_loader.dataset)}")

    batch = next(iter(train_loader))
    print("Sample batch:")
    print(f"  x          : {tuple(batch.x.shape)}  (N x 3)")
    print(f"  edge_index : {tuple(batch.edge_index.shape)}  (2 x E)")
    print(f"  batch      : {tuple(batch.batch.shape)}  (N,)")
    print(f"  y          : {tuple(batch.y.shape)}  -> {batch.y.tolist()}")
