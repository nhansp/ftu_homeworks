"""Loss functions for imbalanced multi class classification."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def compute_class_weights(labels: Sequence[int], num_classes: int = 3) -> torch.Tensor:
    """Inverse frequency class weights normalised to mean one.

    Returns a one dimensional tensor of length ``num_classes`` suitable for
    ``nn.CrossEntropyLoss(weight=...)``.
    """
    counts = np.bincount(np.asarray(labels), minlength=num_classes).astype(np.float64)
    if (counts == 0).any():
        raise ValueError(f"Class with zero examples, counts={counts.tolist()}")
    inv = counts.sum() / (num_classes * counts)
    inv = inv / inv.mean()
    return torch.tensor(inv, dtype=torch.float32)


class FocalLoss(nn.Module):
    """Multi class focal loss from Lin et al., 2017.

    L equals minus alpha_y times one minus p_y to the gamma times log p_y.

    Args:
        gamma: focusing parameter. Higher values down weight easy examples.
            gamma equal to zero recovers weighted cross entropy.
        alpha: optional per class weights tensor of shape (num_classes,).
    """

    def __init__(self, gamma: float = 2.0, alpha: torch.Tensor | None = None):
        super().__init__()
        self.gamma = float(gamma)
        if alpha is not None:
            self.register_buffer("alpha", alpha.float())
        else:
            self.alpha = None

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        log_probs = F.log_softmax(logits, dim=-1)
        log_pt = log_probs.gather(1, target.unsqueeze(1)).squeeze(1)
        pt = log_pt.exp()
        focal_factor = (1.0 - pt).clamp(min=0.0).pow(self.gamma)
        loss = -focal_factor * log_pt
        if self.alpha is not None:
            loss = loss * self.alpha[target]
        return loss.mean()
