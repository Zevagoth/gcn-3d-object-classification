"""
Milestone 2 / 3 - GCN model for 3D object classification.

The model takes a point cloud (turned into a graph in data.py) and
predicts which ModelNet10 class it belongs to.

This is the same model from Milestone 2, with one small change: the
number of GCN layers is now a parameter, so for Milestone 3 we can try
2, 3, 4, 5 layers and see what works best.

Inputs (a PyG batch):
    x          - point coordinates, shape (N, 3)
    edge_index - graph edges (from kNN), shape (2, E)
    batch      - tells which graph each point belongs to, shape (N,)
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.nn import BatchNorm1d, Linear, ModuleList
from torch_geometric.nn import GCNConv, global_mean_pool


class GCN3DClassifier(torch.nn.Module):
    """GCN-based classifier for ModelNet10 point clouds."""

    def __init__(
        self,
        in_channels: int = 3,
        hidden_channels: int = 128,
        num_classes: int = 10,
        num_gcn_layers: int = 3,
        dropout: float = 0.5,
    ):
        super().__init__()

        if num_gcn_layers < 1:
            raise ValueError("num_gcn_layers must be at least 1")

        # Stack of GCN layers (each one is GCNConv + BatchNorm).
        # The first layer takes 3 input channels (xyz) and the rest take
        # hidden_channels.
        self.convs = ModuleList()
        self.bns = ModuleList()
        for layer_idx in range(num_gcn_layers):
            in_dim = in_channels if layer_idx == 0 else hidden_channels
            self.convs.append(GCNConv(in_dim, hidden_channels))
            self.bns.append(BatchNorm1d(hidden_channels))

        # Two fully connected layers at the end for the final prediction.
        self.lin1 = Linear(hidden_channels, 64)
        self.lin2 = Linear(64, num_classes)

        # We use dropout to reduce overfitting.
        self.dropout = dropout
        self.num_gcn_layers = num_gcn_layers
        self.hidden_channels = hidden_channels

    def forward(self, x, edge_index, batch):
        """Run the model on one batch of graphs."""

        # Pass the points through every GCN block.
        # The pattern in each block is: Conv -> BN -> ReLU -> Dropout.
        for conv, bn in zip(self.convs, self.bns):
            x = conv(x, edge_index)
            x = bn(x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)

        # Convert the per-point features into one feature vector per object.
        x = global_mean_pool(x, batch)

        # Classification head (gives the class scores).
        x = self.lin1(x)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.lin2(x)

        return x


if __name__ == "__main__":
    # Quick sanity check: print the model and how many parameters it has.
    model = GCN3DClassifier(in_channels=3, hidden_channels=128, num_classes=10)
    print(model)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"\nTotal parameters: {total_params:,}")
