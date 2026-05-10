"""PyTorch Lightning module for stage-1 SupCon training."""

from __future__ import annotations

import pytorch_lightning as pl
import torch

from src.loss import supcon_with_category_loss
from src.model import DualPathEncoder


class FlowEncoderModule(pl.LightningModule):
    """Trains :class:`DualPathEncoder` with SupCon + cross-category repulsion."""

    def __init__(
        self,
        label_to_category: torch.Tensor,
        *,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        temperature: float = 0.07,
        category_weight: float = 0.5,
        embed_dim: int = 128,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(ignore=["label_to_category"])
        self.lr = lr
        self.weight_decay = weight_decay
        self.temperature = temperature
        self.category_weight = category_weight
        self.encoder = DualPathEncoder(embed_dim=embed_dim, dropout=dropout)
        self.register_buffer("label_to_category", label_to_category.clone(), persistent=False)

    def forward(self, ppi: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        return self.encoder(ppi, context)

    def training_step(self, batch: dict, batch_idx: int) -> torch.Tensor:
        z = self.encoder(batch["ppi"], batch["context"])
        app = batch["app"]
        cat = self.label_to_category[app]
        loss = supcon_with_category_loss(
            z,
            app,
            cat,
            temperature=self.temperature,
            category_weight=self.category_weight,
        )
        self.log("train_loss", loss, prog_bar=True, batch_size=app.size(0))
        return loss

    def configure_optimizers(self):
        opt = torch.optim.Adam(
            self.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay,
        )
        return opt
