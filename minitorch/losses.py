"""Loss functions composed from Tensor ops
"""

from __future__ import annotations

import numpy as np

from .tensor import Tensor

def cross_entropy(logits: Tensor, targets: np.ndarray) -> Tensor:
    """Mean softmax cross-entropy, logits (N, C) and int targets (N,)"""
    targets = np.asarray(targets)
    if logits.ndim != 2 or targets.shape != (logits.shape[0],):
        raise ValueError(f"expected logits (N, C) and targets (N,), got {logits.shape} and {targets.shape}")

    # subtract row max for stability, a constant so grads are unchanged
    shifted = logits - logits.value.max(axis=1, keepdims=True)
    log_probs = shifted - shifted.exp().sum(axis=1, keepdims=True).log()

    one_hot = np.eye(logits.shape[1], dtype=logits.dtype)[targets]
    return -(log_probs * one_hot).sum(axis=1).mean()


def mse_loss(pred: Tensor, target) -> Tensor:
    """Mean squared error"""
    return ((pred - target) ** 2).mean()
