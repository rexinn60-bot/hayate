"""Hayate model — a tiny neural stroke decoder.

Input : style latent z (8 dims) + frame time t in [0, 1]
Output: the full flat stroke vector (every point of every stroke slot)

It is a plain MLP (~0.8M parameters) so that it can be trained from
scratch on a 2-core CPU inside GitHub Actions in a few minutes.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class HayateNet(nn.Module):
    def __init__(self, z_dim: int = 8, out_dim: int = 2608, hidden: int = 256):
        super().__init__()
        self.z_dim = z_dim
        self.out_dim = out_dim
        self.hidden = hidden
        self.net = nn.Sequential(
            nn.Linear(z_dim + 1, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, z: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        if t.dim() == 1:
            t = t.unsqueeze(-1)
        return self.net(torch.cat([z, t], dim=-1))


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
