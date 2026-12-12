"""Baseline clásico: ClassicalPINN (MLP 4 capas ocultas × 50 neuronas, Tanh).

Migrado tal cual desde models.py (AGENTS.md §2: un archivo por modelo).
"""
import torch
from torch import nn


class ClassicalPINN(nn.Module):
    """MLP 4 capas ocultas × 50 neuronas, Tanh (AGENTS.md §5)."""

    def __init__(self, n_hidden=4, width=50):
        super().__init__()
        layers = []
        in_dim = 2  # (x, t)
        for _ in range(n_hidden):
            layers += [nn.Linear(in_dim, width), nn.Tanh()]
            in_dim = width
        layers.append(nn.Linear(width, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x, t):
        """(N,1), (N,1) -> (N,1)"""
        return self.net(torch.cat([x, t], dim=-1))
