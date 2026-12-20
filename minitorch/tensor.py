"""Wrapper for numpy ndarray to maintain autograd bookkeeping.
"""

from __future__ import annotations
from typing import Optional, Tuple

import numpy as np

from . import function, ops

DEFAULT_DTYPE = np.float32


def _to_array(value, dtype=None) -> np.ndarray:
    if isinstance(value, Tensor):
        value = value.value
    if dtype is not None:
        return np.asarray(value, dtype=dtype)
    if isinstance(value, np.ndarray):
        return value
    arr = np.asarray(value)
    return arr.astype(DEFAULT_DTYPE) if arr.dtype.kind == "f" else arr


class Tensor:
    """
    A tensor is an ndarray with additional autograd bookkeeping.
    """

    # -------------------------- Constructors --------------------------

    def __init__(self, value, requires_grad: bool = False, dtype=None):
        arr = _to_array(value, dtype)
        if requires_grad and arr.dtype.kind != "f":
            raise TypeError(f"only floating-point tensors can require grad, got {arr.dtype}")

        self.value: np.ndarray = arr
        self.requires_grad: bool = requires_grad
        self.grad: Optional[np.ndarray] = None
        self._node: Optional[function.Function] = None
    
    @staticmethod
    def zeros(*shape: int, requires_grad: bool = False, dtype=DEFAULT_DTYPE) -> "Tensor":
        return Tensor(np.zeros(shape, dtype=dtype), requires_grad=requires_grad)

    @staticmethod
    def ones(*shape: int, requires_grad: bool = False, dtype=DEFAULT_DTYPE) -> "Tensor":
        return Tensor(np.ones(shape, dtype=dtype), requires_grad=requires_grad)

    @staticmethod
    def randn(*shape: int, requires_grad: bool = False, dtype=DEFAULT_DTYPE,
              rng: Optional[np.random.Generator] = None) -> "Tensor":
        rng = rng if rng is not None else np.random.default_rng()
        return Tensor(rng.standard_normal(shape).astype(dtype), requires_grad=requires_grad)


    # -------------------------- Properties --------------------------

    @property
    def shape(self) -> Tuple[int, ...]:
        return self.value.shape

    @property
    def ndim(self) -> int:
        return self.value.ndim

    @property
    def size(self) -> int:
        return self.value.size

    @property
    def dtype(self) -> np.dtype:
        return self.value.dtype

    def __len__(self) -> int:
        return len(self.value)

    def item(self):
        return self.value.item()

    def __repr__(self) -> str:
        body = np.array2string(self.value, precision=4, separator=", ", prefix="Tensor(")
        if self._node is not None:
            tag = f", node={self._node.__class__.__name__}"
        elif self.requires_grad:
            tag = ", requires_grad=True"
        else:
            tag = ""
        return f"Tensor({body}{tag})"

    def detach(self) -> "Tensor":
        # New leaf sharing this tensor's memory, cut off from the graph.
        return Tensor(self.value)

    # -------------------------- Autograd --------------------------

    # Backward pass: compute gradients and propagate them through the computation graph.

    def backward(self, grad=None) -> None:
        # Accumulate gradients of this tensor into every reachable leaf's .grad.

        if not self.requires_grad:
            raise RuntimeError("backward() called on a tensor that does not require grad")

        # validate grad shape/type
        if grad is None:
            if self.size != 1:
                raise RuntimeError(f"grad must be given for non-scalar outputs (shape {self.shape})")
            grad = np.ones_like(self.value)
        else:
            # Always copy the grad to avoid later accumulation from modifying the original array
            grad = _to_array(grad, self.dtype).copy()
            if grad.shape != self.shape:
                raise ValueError(f"grad shape {grad.shape} != tensor shape {self.shape}")
        
        function.run_backward(self, grad)

    # -------------------------- Operator wiring --------------------------

    # Make `ndarray <op> Tensor` defer to our ops instead of numpy broadcasting over the Tensor
    __array_ufunc__ = None

    def _lift(self, other) -> "Tensor":
        # Wrap a scalar / array / list as a constant Tensor with *our* dtype
        if isinstance(other, Tensor):
            return other
        return Tensor(other, dtype=self.dtype)

    def __add__(self, other):
        return ops.Add.apply(self, self._lift(other))

    def __radd__(self, other):
        return ops.Add.apply(self._lift(other), self)

    def __sub__(self, other):
        return ops.Sub.apply(self, self._lift(other))

    def __rsub__(self, other):
        return ops.Sub.apply(self._lift(other), self)

    def __mul__(self, other):
        return ops.Mul.apply(self, self._lift(other))

    def __rmul__(self, other):
        return ops.Mul.apply(self._lift(other), self)

    def __truediv__(self, other):
        return ops.Div.apply(self, self._lift(other))

    def __rtruediv__(self, other):
        return ops.Div.apply(self._lift(other), self)

    def __matmul__(self, other):
        return ops.MatMul.apply(self, self._lift(other))

    def __rmatmul__(self, other):
        return ops.MatMul.apply(self._lift(other), self)

    def __neg__(self):
        return ops.Neg.apply(self)

    def __pow__(self, exponent):
        if isinstance(exponent, Tensor):
            raise NotImplementedError("tensor exponents not supported")
        return ops.Pow.apply(self, exponent=float(exponent))

    def exp(self):
        return ops.Exp.apply(self)

    def log(self):
        return ops.Log.apply(self)

    def relu(self):
        return ops.ReLU.apply(self)

    def sigmoid(self):
        return ops.Sigmoid.apply(self)

    def sum(self, axis=None, keepdims: bool = False):
        return ops.Sum.apply(self, axis=axis, keepdims=keepdims)

    def mean(self, axis=None, keepdims: bool = False):
        """Composite: no Mean op needed; autograd differentiates sum * const."""
        s = self.sum(axis=axis, keepdims=keepdims)
        return s * (s.size / self.size)

    def reshape(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        return ops.Reshape.apply(self, shape=shape)

    def transpose(self, *axes):
        if len(axes) == 1 and isinstance(axes[0], (tuple, list)):
            axes = tuple(axes[0])
        return ops.Transpose.apply(self, axes=axes or None)

    @property
    def T(self):
        return self.transpose()
