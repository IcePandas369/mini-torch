"""Differentiable ops: Function subclasses that work on raw ndarrays.

Every op follows the same shape:
  forward(self, *arrays, **config)  -> compute the output, save what backward will need
  backward(self, grad_out)          -> one grad per tensor input (tuple)
"""
from __future__ import annotations

from typing import Optional, Tuple, Union

import numpy as np

from .function import Function, Grads


def _unbroadcast(grad: np.ndarray, shape: Tuple[int, ...]) -> np.ndarray:
    """Helper to reduce `grad` (shaped like a broadcast result) back to ``shape``.

    If an input of shape ``shape`` was broadcast up to ``grad.shape`` in the
    forward pass, return dL/d(input) given dL/d(broadcast input) = `grad`.
    """
    # no broadcasting happened
    if grad.shape == tuple(shape):
        return grad

    # drop added leading axes
    extra = grad.ndim - len(shape)
    if extra > 0:
        grad = np.sum(grad, axis=tuple(range(extra)))

    # sum over axes that were stretched to size 1 in the input shape
    axes = [i for i in range(len(shape)) if shape[i] == 1 and grad.shape[i] != 1]
    if axes:
        grad = np.sum(grad, axis=tuple(axes), keepdims=True)

    return np.reshape(grad, shape)


# ------------------------------- Binary Elementwise Ops -------------------------------

class Add(Function):
    """Elementwise a + b"""

    def forward(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        self.a = a
        self.b = b
        return a + b

    def backward(self, grad_out: np.ndarray) -> Grads:
        # needs_input_grad is set by apply(); skip work for constant inputs.
        grad_a = grad_b = None
        if self.needs_input_grad[0]:
            grad_a = _unbroadcast(grad_out, self.a.shape)
        if self.needs_input_grad[1]:
            grad_b = _unbroadcast(grad_out, self.b.shape)
        return grad_a, grad_b

class Sub(Function):
    """Elementwise a - b"""

    def forward(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        self.a = a
        self.b = b
        return a - b

    def backward(self, grad_out: np.ndarray) -> Grads:
        grad_a = grad_b = None
        if self.needs_input_grad[0]:
            grad_a = _unbroadcast(grad_out, self.a.shape)
        if self.needs_input_grad[1]:
            grad_b = _unbroadcast(-grad_out, self.b.shape)
        return grad_a, grad_b

class Mul(Function):
    """Elementwise a * b"""

    def forward(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        self.a = a
        self.b = b
        return a * b

    def backward(self, grad_out: np.ndarray) -> Grads:
        grad_a = grad_b = None
        if self.needs_input_grad[0]:
            grad_a = _unbroadcast(grad_out * self.b, self.a.shape)
        if self.needs_input_grad[1]:
            grad_b = _unbroadcast(grad_out * self.a, self.b.shape)
        return grad_a, grad_b

class Div(Function):
    """Elementwise a / b"""

    def forward(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        self.a = a
        self.b = b
        return a / b

    def backward(self, grad_out: np.ndarray) -> Grads:
        grad_a = grad_b = None
        if self.needs_input_grad[0]:
            grad_a = _unbroadcast(grad_out / self.b, self.a.shape)
        if self.needs_input_grad[1]:
            grad_b = _unbroadcast(-grad_out * self.a / (self.b ** 2), self.b.shape)
        return grad_a, grad_b


# ------------------------------- Unary Elementwise Ops -------------------------------

class Neg(Function):
    """Elementwise -a"""

    def forward(self, a: np.ndarray) -> np.ndarray:
        return -a

    def backward(self, grad_out: np.ndarray) -> Grads:
        grad_a = None
        if self.needs_input_grad[0]:
            grad_a = -grad_out
        return (grad_a,)

class Pow(Function):
    """Elementwise a ** exponent (exponent is a constant, not a Tensor)"""

    def forward(self, a: np.ndarray, exponent: float) -> np.ndarray:
        self.a = a
        self.exponent = exponent
        return a ** exponent

    def backward(self, grad_out: np.ndarray) -> Grads:
        grad_a = None
        if self.needs_input_grad[0]:
            grad_a = grad_out * self.exponent * (self.a ** (self.exponent - 1))
        return (grad_a,)

class Exp(Function):
    """Elementwise exp(a)"""

    def forward(self, a: np.ndarray) -> np.ndarray:
        self.out = np.exp(a)
        return self.out

    def backward(self, grad_out: np.ndarray) -> Grads:
        grad_a = None
        if self.needs_input_grad[0]:
            grad_a = grad_out * self.out
        return (grad_a,)

class Log(Function):
    """Elementwise log(a)"""

    def forward(self, a: np.ndarray) -> np.ndarray:
        self.a = a
        return np.log(a)

    def backward(self, grad_out: np.ndarray) -> Grads:
        grad_a = None
        if self.needs_input_grad[0]:
            grad_a = grad_out / self.a
        return (grad_a,)


# ----------------------------------- Activation Ops -----------------------------------

class ReLU(Function):
    """Elementwise max(0, a)"""

    def forward(self, a: np.ndarray) -> np.ndarray:
        self.a = a
        return np.maximum(0, a)

    def backward(self, grad_out: np.ndarray) -> Grads:
        grad_a = None
        if self.needs_input_grad[0]:
            grad_a = grad_out * (self.a > 0)
        return (grad_a,)

class Sigmoid(Function):
    """Elementwise 1 / (1 + exp(-a))"""

    def forward(self, a: np.ndarray) -> np.ndarray:
        # stable form of 1 / (1 + exp(-a))
        self.out = np.exp(-np.logaddexp(0, -a))
        return self.out

    def backward(self, grad_out: np.ndarray) -> Grads:
        grad_a = None
        if self.needs_input_grad[0]:
            grad_a = grad_out * self.out * (1 - self.out)
        return (grad_a,)


# --------------------------------- Linear Algebra Ops ---------------------------------

class MatMul(Function):
    """Matrix product a @ b (2-D inputs only)"""

    def forward(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        self.a = a
        self.b = b
        return a @ b

    def backward(self, grad_out: np.ndarray) -> Grads:
        grad_a = grad_b = None
        if self.needs_input_grad[0]:
            grad_a = grad_out @ self.b.T
        if self.needs_input_grad[1]:
            grad_b = self.a.T @ grad_out
        return grad_a, grad_b


# ----------------------------- Reductions / Reshaping Ops -----------------------------

Axis = Optional[Union[int, Tuple[int, ...]]]


class Sum(Function):
    """Sum of a over axis (all elements if axis is None)"""

    def forward(self, a: np.ndarray, axis: Axis = None, keepdims: bool = False) -> np.ndarray:
        self.a_shape = a.shape
        self.axis = axis
        self.keepdims = keepdims
        return np.asarray(np.sum(a, axis=axis, keepdims=keepdims))

    def backward(self, grad_out: np.ndarray) -> Grads:
        grad_a = None
        if self.needs_input_grad[0]:
            g = grad_out
            if self.axis is not None and not self.keepdims:
                g = np.expand_dims(g, self.axis)  # restore summed axes
            # copy since broadcast_to is read-only
            grad_a = np.broadcast_to(g, self.a_shape).copy()
        return (grad_a,)

class Max(Function):
    """Max of all elements of a"""

    def forward(self, a: np.ndarray) -> np.ndarray:
        self.a = a
        self.out = np.max(a)
        return np.asarray(self.out)

    def backward(self, grad_out: np.ndarray) -> Grads:
        grad_a = None
        if self.needs_input_grad[0]:
            # split grad evenly across ties, int() keeps float32
            mask = self.a == self.out
            grad_a = grad_out * mask / int(mask.sum())
        return (grad_a,)

class Reshape(Function):
    """Reshape a to shape"""

    def forward(self, a: np.ndarray, shape: Tuple[int, ...]) -> np.ndarray:
        self.a_shape = a.shape
        return np.reshape(a, shape)

    def backward(self, grad_out: np.ndarray) -> Grads:
        grad_a = None
        if self.needs_input_grad[0]:
            grad_a = np.reshape(grad_out, self.a_shape)
        return (grad_a,)

class Transpose(Function):
    """Permute a's axes (reverse them if axes is None)"""

    def forward(self, a: np.ndarray, axes: Optional[Tuple[int, ...]] = None) -> np.ndarray:
        self.axes = axes
        return np.transpose(a, axes)

    def backward(self, grad_out: np.ndarray) -> Grads:
        grad_a = None
        if self.needs_input_grad[0]:
            if self.axes is None:
                grad_a = np.transpose(grad_out)
            else:
                # inverse permutation
                ndim = grad_out.ndim
                inverse = np.argsort([ax % ndim for ax in self.axes])
                grad_a = np.transpose(grad_out, inverse)
        return (grad_a,)
