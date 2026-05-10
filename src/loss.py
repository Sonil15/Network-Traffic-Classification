"""Supervised contrastive loss with an extra cross-category repulsion term."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def supervised_contrastive_loss(
    z: torch.Tensor,
    labels: torch.Tensor,
    *,
    temperature: float = 0.07,
) -> torch.Tensor:
    """
    Multi-positive supervised contrastive loss (Khosla et al.).
    ``z`` must be L2-normalized (cosine similarity = dot product).
    ``labels`` shape ``(B,)``; samples with the same label are positives.
    """
    device = z.device
    b = z.size(0)
    if b < 2:
        return z.sum() * 0.0

    labels = labels.view(-1, 1)
    mask = torch.eq(labels, labels.T).float().to(device)
    eye = torch.eye(b, device=device)
    mask_pos = mask - eye

    sim = torch.matmul(z, z.T) / temperature
    logits_max = sim.max(dim=1, keepdim=True)[0].detach()
    logits = sim - logits_max

    logits_mask = 1.0 - eye
    exp_logits = torch.exp(logits) * logits_mask
    log_denom = torch.log(exp_logits.sum(dim=1, keepdim=True) + 1e-12)
    log_prob = logits - log_denom

    num_pos = mask_pos.sum(dim=1)
    mean_log_prob_pos = (mask_pos * log_prob).sum(dim=1) / num_pos.clamp_min(1.0)
    loss = -mean_log_prob_pos
    valid = num_pos > 0
    if not valid.any():
        return z.sum() * 0.0
    return loss[valid].mean()


def category_repulsion_loss(z: torch.Tensor, category_ids: torch.Tensor) -> torch.Tensor:
    """
    Penalize high cosine similarity between embeddings whose service categories differ.
    ``category_ids`` shape ``(B,)`` (integer category indices).
    """
    b = z.size(0)
    if b < 2:
        return z.sum() * 0.0

    sim = torch.matmul(z, z.T)
    c = category_ids.view(-1, 1)
    cross = ((c != c.T).float()) * (1.0 - torch.eye(b, device=z.device))
    denom = cross.sum().clamp_min(1.0)
    return (F.relu(sim) * cross).sum() / denom


def supcon_with_category_loss(
    z: torch.Tensor,
    app_labels: torch.Tensor,
    category_ids: torch.Tensor,
    *,
    temperature: float = 0.07,
    category_weight: float = 0.5,
) -> torch.Tensor:
    """Combined training objective from ``INSTRUCTIONS.md``."""
    l_sup = supervised_contrastive_loss(z, app_labels, temperature=temperature)
    l_cat = category_repulsion_loss(z, category_ids)
    return l_sup + category_weight * l_cat
