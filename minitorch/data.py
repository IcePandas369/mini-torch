"""Toy dataset, train/val split, and mini-batch loader
"""

from __future__ import annotations

import math
from typing import Iterator, Optional, Tuple

import numpy as np

from .tensor import DEFAULT_DTYPE, Tensor

def _rng(rng: Optional[np.random.Generator]) -> np.random.Generator:
    return rng if rng is not None else np.random.default_rng()


# ------------------------------- Dataset -------------------------------

def make_spirals(n_per_class: int = 100, n_classes: int = 3, noise: float = 0.2,
                 rng: Optional[np.random.Generator] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Interleaved spiral arms, X (N, 2) and int labels y (N,)"""
    rng = _rng(rng)
    xs, ys = [], []
    for c in range(n_classes):
        r = np.linspace(0.0, 1.0, n_per_class)
        angle = np.linspace(4 * c, 4 * (c + 1), n_per_class) + noise * rng.standard_normal(n_per_class)
        xs.append(np.stack([r * np.sin(angle), r * np.cos(angle)], axis=1))
        ys.append(np.full(n_per_class, c, dtype=np.int64))
    return np.concatenate(xs).astype(DEFAULT_DTYPE), np.concatenate(ys)


def train_val_split(X: np.ndarray, y: np.ndarray, val_frac: float = 0.2,
                    rng: Optional[np.random.Generator] = None
                    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Shuffle once then slice, returns X_train, y_train, X_val, y_val"""
    if len(X) != len(y):
        raise ValueError(f"X has {len(X)} rows but y has {len(y)}")
    if not 0.0 <= val_frac < 1.0:
        raise ValueError(f"val_frac must be in [0, 1), got {val_frac}")

    perm = _rng(rng).permutation(len(X))
    n_val = int(round(len(X) * val_frac))
    val_idx, train_idx = perm[:n_val], perm[n_val:]
    return X[train_idx], y[train_idx], X[val_idx], y[val_idx]


# ------------------------------- Loader -------------------------------

class DataLoader:
    """Iterable of (X_batch Tensor, y_batch ndarray), reshuffled every epoch"""

    def __init__(self, X: np.ndarray, y: np.ndarray, batch_size: int = 32,
                 shuffle: bool = True, drop_last: bool = False,
                 rng: Optional[np.random.Generator] = None):
        if len(X) != len(y):
            raise ValueError(f"X has {len(X)} rows but y has {len(y)}")
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")

        X = np.asarray(X)
        self.X = X.astype(DEFAULT_DTYPE) if X.dtype.kind == "f" else X  # match param dtype
        self.y = np.asarray(y)
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.rng = _rng(rng)

    def __len__(self) -> int:
        n = len(self.X)
        return n // self.batch_size if self.drop_last else math.ceil(n / self.batch_size)

    def __iter__(self) -> Iterator[Tuple[Tensor, np.ndarray]]:
        n = len(self.X)
        order = self.rng.permutation(n) if self.shuffle else np.arange(n)
        for start in range(0, n, self.batch_size):
            idx = order[start:start + self.batch_size]
            if self.drop_last and len(idx) < self.batch_size:
                break
            # fancy indexing copies, batches never alias the dataset
            yield Tensor(self.X[idx]), self.y[idx]
