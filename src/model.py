"""Dual-path encoder: Transformer over PPI sequence + context MLP, 128-d L2-normalized embeddings."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DualPathEncoder(nn.Module):
    """
    Path A: PPI tensor ``(B, 3, 30)`` → TransformerEncoder → global average pool → ``d_model``.
    Path B: context vector ``(B, 9)`` → MLP with two hidden layers of 32 units.
    Fusion: concatenate → projection head → 128-d unit vectors.
    """

    def __init__(
        self,
        *,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        context_dim: int = 9,
        embed_dim: int = 128,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.input_proj = nn.Linear(3, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.context_mlp = nn.Sequential(
            nn.Linear(context_dim, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, 32),
            nn.ReLU(inplace=True),
        )
        fused_dim = d_model + 32
        self.projection = nn.Sequential(
            nn.Linear(fused_dim, embed_dim),
            nn.ReLU(inplace=True),
            nn.Linear(embed_dim, embed_dim),
        )
        self.embed_dim = embed_dim

    def forward(self, ppi: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        # (B, 3, 30) → (B, 30, 3)
        x = ppi.transpose(1, 2)
        x = self.input_proj(x)
        x = self.transformer(x)
        x = x.mean(dim=1)
        c = self.context_mlp(context)
        z = torch.cat([x, c], dim=1)
        z = self.projection(z)
        z = F.normalize(z, p=2, dim=1)
        return z
