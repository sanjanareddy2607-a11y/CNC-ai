# src/m3_gnn_model.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv, BatchNorm


class FaceGNN(nn.Module):
    """Graph model: each face looks at its neighbours (through the edges) before deciding."""
    def __init__(self, in_dim=11, edge_dim=5, hidden=128, n_classes=25,
                 layers=4, heads=4, dropout=0.2):
        super().__init__()
        self.inp = nn.Linear(in_dim, hidden)
        self.convs = nn.ModuleList([
            GATv2Conv(hidden, hidden // heads, heads=heads, edge_dim=edge_dim)
            for _ in range(layers)])
        self.norms = nn.ModuleList([BatchNorm(hidden) for _ in range(layers)])
        self.dropout = dropout
        self.out = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Dropout(dropout), nn.Linear(hidden, n_classes))

    def forward(self, data):
        h = F.relu(self.inp(data.x))
        for conv, norm in zip(self.convs, self.norms):
            h2 = conv(h, data.edge_index, data.edge_attr)
            h = F.relu(norm(h2)) + h        # residual connection
            h = F.dropout(h, self.dropout, self.training)
        return self.out(h)


class FaceMLP(nn.Module):
    """Baseline: same face inputs but NO neighbours. Shows that the graph matters."""
    def __init__(self, in_dim=11, hidden=128, n_classes=25, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Dropout(dropout), nn.Linear(hidden, n_classes))

    def forward(self, data):
        return self.net(data.x)