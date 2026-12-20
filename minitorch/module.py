"""Parameter and Module class are the building blocks for
composing layers of a neural network.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, Iterator, Set, Tuple

import numpy as np

from .tensor import Tensor

class Parameter(Tensor):
    """A leaf Tensor that Modules register and optimizers update"""

    def __init__(self, value):
        if isinstance(value, Tensor):
            value = value.value.copy()
        elif isinstance(value, np.ndarray):
            value = value.copy()
        super().__init__(value, requires_grad=True)

    def __repr__(self) -> str:
        return f"Parameter(shape={self.shape}, dtype={self.dtype})"


class Module(ABC):
    """Base class for layers and models.
        - Registers parameters and submodules, and 
        - provides a common interface for forwarding
    """

    # declared for the annoying type checker
    _parameters: Dict[str, Parameter]
    _modules: Dict[str, "Module"]
    training: bool

    def __init__(self) -> None:
        object.__setattr__(self, "_parameters", {})
        object.__setattr__(self, "_modules", {})
        object.__setattr__(self, "training", True)


    # ------------------------------------- Registration -------------------------------------

    def __setattr__(self, name: str, value) -> None:
        if "_parameters" not in self.__dict__:
            raise AttributeError(
                f"{type(self).__name__}: call super().__init__() before assigning attributes"
            )
        # Drop any stale registration first
        self._parameters.pop(name, None)
        self._modules.pop(name, None)
        if isinstance(value, Parameter):
            self._parameters[name] = value
        elif isinstance(value, Module):
            self._modules[name] = value
        object.__setattr__(self, name, value)

    def __delattr__(self, name: str) -> None:
        self._parameters.pop(name, None)
        self._modules.pop(name, None)
        object.__delattr__(self, name)


    # ------------------------------------- Running -------------------------------------

    @abstractmethod
    def forward(self, *args: Any, **kwargs: Any) -> Any:
        """Compute the output from Tensor ops only. Subclasses must implement."""
        pass

    def __call__(self, *args, **kwargs):
        # Single entry point: the place to add hooks / checks later.
        return self.forward(*args, **kwargs)


    # ----------------------------------- Tree traversal -----------------------------------

    def named_children(self) -> Iterator[Tuple[str, "Module"]]:
        yield from self._modules.items()

    def children(self) -> Iterator["Module"]:
        yield from self._modules.values()

    def modules(self) -> Iterator["Module"]:
        """This module and every descendant, depth-first."""
        yield self
        for child in self.children():
            yield from child.modules()

    def named_parameters(self, prefix: str = "") -> Iterator[Tuple[str, Parameter]]:
        """Yield (dotted_name, param) for this module and all descendants:
        own parameters first, then each child's, in assignment order.

        A Parameter shared by several modules (tied weights) is yielded once,
        under the first name it is reached by.
        """
        seen: Set[int] = set()
        for name, p in self._all_named_parameters(prefix):
            if id(p) not in seen:
                seen.add(id(p))
                yield name, p

    def _all_named_parameters(self, prefix: str) -> Iterator[Tuple[str, Parameter]]:
        for name, p in self._parameters.items():
            yield prefix + name, p
        for name, child in self._modules.items():
            yield from child._all_named_parameters(prefix + name + ".")

    def parameters(self) -> Iterator[Parameter]:
        """A generator: optimizers should materialize it with list()."""
        for _, p in self.named_parameters():
            yield p


    # ----------------------------------- Mode and gradients -----------------------------------

    def train(self, mode: bool = True) -> "Module":
        """Set training mode on this module and every descendant."""
        self.training = mode
        for child in self.children():
            child.train(mode)
        return self

    def eval(self) -> "Module":
        return self.train(False)

    def zero_grad(self) -> None:
        for p in self.parameters():
            p.grad = None


    # ------------------------------------- Checkpointing -------------------------------------

    def state_dict(self) -> Dict[str, np.ndarray]:
        """{dotted_name: copy of the parameter's array}. Copies, so later
        training can't change a saved checkpoint."""
        return {name: p.value.copy() for name, p in self.named_parameters()}

    def load_state_dict(self, state: Dict[str, np.ndarray]) -> None:
        """Strict load: keys and shapes must match exactly.

        Writes *into* the existing Parameter arrays rather than replacing the
        Parameter objects, because optimizers hold references to them.
        """
        own = dict(self.named_parameters())
        missing = own.keys() - state.keys()
        unexpected = state.keys() - own.keys()
        if missing or unexpected:
            raise KeyError(f"missing keys: {sorted(missing)}; unexpected keys: {sorted(unexpected)}")
        for name, p in own.items():
            src = np.asarray(state[name])
            if src.shape != p.shape:
                raise ValueError(f"{name}: checkpoint shape {src.shape} != parameter shape {p.shape}")
            p.value[...] = src


    # ------------------------------------- Display -------------------------------------

    def extra_repr(self) -> str:
        """One-line description of this module's own config; override in layers."""
        return ""

    def __repr__(self) -> str:
        head = f"{type(self).__name__}({self.extra_repr()}"
        if not self._modules:
            return head + ")"
        lines = [head]
        for name, child in self._modules.items():
            child_repr = repr(child).replace("\n", "\n  ")
            lines.append(f"  ({name}): {child_repr}")
        return "\n".join(lines) + "\n)"