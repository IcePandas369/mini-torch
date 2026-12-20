"""Weight initializers for neural networks e.g. He initialization"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np

from .tensor import DEFAULT_DTYPE

def _rng(rng: Optional[np.random.Generator]) -> np.random.Generator:
    return rng if rng is not None else np.random.default_rng()

def he_init(shape: Tuple[int, ...], fan_in: int,
                    rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """He init for ReLU nets: U(-b, b) with b = sqrt(6 / fan_in), so Var[w] = 2 / fan_in.
    Keeps activation scale roughly constant from layer to layer under ReLU."""
    bound = math.sqrt(6.0 / fan_in)
    return _rng(rng).uniform(-bound, bound, size=shape).astype(DEFAULT_DTYPE)


def glorot_init(shape: Tuple[int, ...], fan_in: int, fan_out: int,
                   rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """Glorot init for sigmoid nets: Var[w] = 2 / (fan_in + fan_out)."""
    bound = math.sqrt(6.0 / (fan_in + fan_out))
    return _rng(rng).uniform(-bound, bound, size=shape).astype(DEFAULT_DTYPE)


def zeros(shape: Tuple[int, ...]) -> np.ndarray:
    return np.zeros(shape, dtype=DEFAULT_DTYPE)