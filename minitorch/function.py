"""Function classes for implementing differentiable operations along with 
the machinery for backpropagation via autograd engine
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Optional, Tuple

import numpy as np

if TYPE_CHECKING:
    from .tensor import Tensor

Grads = Tuple[Optional[np.ndarray], ...]


# ------------------------------- Grad Mode -------------------------------
"""
Context manager for controlling gradient computation. Necessary for inference
and evaluation, where we don't want to compute gradients. This saves
memory and computation time for forward-pass operations.
"""

_grad_enabled = True


def is_grad_enabled() -> bool:
    return _grad_enabled


class no_grad:

    def __enter__(self) -> "no_grad":
        global _grad_enabled
        self._prev = _grad_enabled
        _grad_enabled = False
        return self

    def __exit__(self, *exc) -> bool:
        global _grad_enabled
        _grad_enabled = self._prev
        return False


# ------------------------------- Function -------------------------------

class Function(ABC):
    def __init__(self) -> None:
        self.inputs: Tuple["Tensor", ...] = ()
        self.needs_input_grad: Tuple[bool, ...] = ()

    @classmethod
    def apply(cls, *inputs: "Tensor", **config) -> "Tensor":
        # Run the op on Tensors and record a graph node if needed.
        
        # Deferred import breaks the cycle tensor -> ops -> function -> tensor.
        from .tensor import Tensor

        assert all(isinstance(t, Tensor) for t in inputs), \
            f"{cls.__name__}.apply expects Tensors, got {[type(t).__name__ for t in inputs]}"

        record = _grad_enabled and any(t.requires_grad for t in inputs)

        node = cls()
        out_value = np.asarray(node.forward(*(t.value for t in inputs), **config))
        out = Tensor(out_value, requires_grad=record)

        if record:
            node.inputs = inputs
            node.needs_input_grad = tuple(t.requires_grad for t in inputs)
            out._node = node
        
        return out

    @abstractmethod
    def forward(self, *args: Any, **kwargs: Any) -> np.ndarray:
        """Compute the output from raw ndarrays. Save what backward needs on self."""
        pass

    @abstractmethod
    def backward(self, grad_out: np.ndarray) -> Grads:
        """Map dL/d(output) to (dL/d(input_0), dL/d(input_1), ...)."""
        pass

    def input_grads(self, grad_out: np.ndarray) -> Grads:
        """ call for "backward" + contract checks to catch silent errors """
        name = type(self).__name__
        grads = self.backward(grad_out)
        if not isinstance(grads, tuple):
            raise TypeError(
                f"{name}.backward must return a tuple (use (g,) for one input), "
                f"got {type(grads).__name__}"
            )
        if len(grads) != len(self.inputs):
            raise RuntimeError(
                f"{name}.backward returned {len(grads)} grads for {len(self.inputs)} inputs"
            )
        for i, (t, g) in enumerate(zip(self.inputs, grads)):
            if g is not None and np.shape(g) != t.shape:
                raise RuntimeError(
                    f"{name}.backward: grad for input {i} has shape {np.shape(g)}, "
                    f"input has shape {t.shape}"
                )
        return grads

    def __repr__(self) -> str:
        return f"<{type(self).__name__} node, {len(self.inputs)} inputs>"


# ------------------------------- Backprop Traversal -------------------------------

def build_topo(root: "Tensor") -> list["Tensor"]:
    """Return a topological ordering of the graph rooted at ``root``."""

    order: list["Tensor"] = []
    visited: set[int] = set()
    stack: list[tuple["Tensor", bool]] = [(root, False)]

    while stack:
        t, done = stack.pop()

        if done:
            order.append(t)
            continue

        if id(t) in visited:
            continue
        visited.add(id(t))

        stack.append((t, True))
        if t._node is not None:
            for inp in t._node.inputs:
                if inp.requires_grad and id(inp) not in visited:
                    stack.append((inp, False))

    return order

def run_backward(root: "Tensor", grad: np.ndarray) -> None:
    """Accumulate d(root)/d(leaf) * grad into ``leaf.grad`` for every leaf
    reachable from ``root`` that requires grad.

    Contract:
    - Every node's 'input_grads' runs EXACTLY once 
    - Only leaves get '.grad' written
    """

    topo_order = build_topo(root)
    buffer: dict[int, np.ndarray] = {id(root): grad}

    for t in reversed(topo_order):
        g = buffer.pop(id(t), None)

        if g is None: # no grad reached t
            continue

        node = t._node
        if node is None:  # leaf
            # never alias, copy on first write and out-of-place add after
            if t.grad is None:
                t.grad = g.copy()
            else:
                t.grad = t.grad + g
            continue

        grads = node.input_grads(g)
        for input_tensor, grad_input in zip(node.inputs, grads):
            if grad_input is None or not input_tensor.requires_grad:
                continue

            if id(input_tensor) in buffer:
                buffer[id(input_tensor)] = buffer[id(input_tensor)] + grad_input
            else:
                buffer[id(input_tensor)] = grad_input