"""The two aggregators of the trainer: mean pooling and gated ABMIL.

- `mean`: the mean of the tile embeddings, dropout, and a linear head. The model is a
  function of the bag mean only, so a bag given as its mean (one row) gives the same
  output as the bag itself; the trainer uses that to read an A0 bag once.
- `abmil`: gated ABMIL (Ilse et al. 2018): a linear layer with ReLU and dropout, the gated
  attention a_i = w^T (tanh(V h_i) * sigmoid(U h_i)), the softmax of a over the tiles of
  the bag, the weighted sum of h, and a linear head.

Each model takes one bag, a (tiles, dim) tensor, and returns the logits (one for each
class) and the raw attention score of each tile (None for `mean`). A6 ranks tiles by the
raw score; the softmax does not change the order within a bag.
"""
from __future__ import annotations

import torch
from torch import nn


class MeanPool(nn.Module):
    def __init__(self, dim: int, n_classes: int, dropout: float):
        super().__init__()
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(dim, n_classes)

    def forward(self, x: torch.Tensor):
        return self.head(self.drop(x.mean(0))), None


class GatedABMIL(nn.Module):
    def __init__(self, dim: int, n_classes: int, hidden: int, attention: int, dropout: float):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(), nn.Dropout(dropout))
        self.v = nn.Linear(hidden, attention)
        self.u = nn.Linear(hidden, attention)
        self.w = nn.Linear(attention, 1)
        self.head = nn.Linear(hidden, n_classes)

    def forward(self, x: torch.Tensor):
        h = self.fc(x)
        a = self.w(torch.tanh(self.v(h)) * torch.sigmoid(self.u(h))).squeeze(-1)
        z = torch.softmax(a, dim=0) @ h
        return self.head(z), a


AGGREGATORS = {"mean": MeanPool, "abmil": GatedABMIL}


def build(name: str, dim: int, n_classes: int, params: dict) -> nn.Module:
    """An aggregator with the parameters of `training.aggregators.<name>`."""
    if name not in AGGREGATORS:
        raise ValueError(f"unknown aggregator {name!r}; use one of {sorted(AGGREGATORS)}")
    return AGGREGATORS[name](dim, n_classes, **params)
