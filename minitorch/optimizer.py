"""Implementations of learning algorithms for nn model.
"""

from abc import ABC, abstractmethod

import numpy as np

class Optimizer(ABC):
    def __init__(self, parameters):
        self.parameters = list(parameters)
        if not self.parameters:
            # likely a plain Tensor was used instead of a Parameter
            raise ValueError("optimizer got an empty parameter list")

    @abstractmethod
    def step(self):
        """Update each parameter's value from its grad"""
        pass

    def zero_grad(self):
        for p in self.parameters:
            p.grad = None

class SGD(Optimizer):
    """Stochastic Gradient descent, with optional momentum"""

    def __init__(self, parameters, lr=0.01, momentum=0.0):
        super().__init__(parameters)
        self.lr = lr
        self.momentum = momentum
        self.velocities = [np.zeros_like(p.value) for p in self.parameters]

    def step(self):
        for i, p in enumerate(self.parameters):
            if p.grad is None:
                continue
            if self.momentum:
                self.velocities[i] = self.momentum * self.velocities[i] - self.lr * p.grad
                p.value += self.velocities[i]
            else:
                p.value -= self.lr * p.grad

class Adam(Optimizer):
    def __init__(self, parameters, lr=0.001, betas=(0.9, 0.999), eps=1e-8):
        super().__init__(parameters)
        self.lr = lr
        self.betas = betas
        self.eps = eps
        self.m = [np.zeros_like(p.value) for p in self.parameters]
        self.v = [np.zeros_like(p.value) for p in self.parameters]
        self.t = 0

    def step(self):
        self.t += 1
        for i, p in enumerate(self.parameters):
            if p.grad is not None:
                self.m[i] = self.betas[0] * self.m[i] + (1 - self.betas[0]) * p.grad
                self.v[i] = self.betas[1] * self.v[i] + (1 - self.betas[1]) * (p.grad ** 2)

                m_hat = self.m[i] / (1 - self.betas[0] ** self.t)
                v_hat = self.v[i] / (1 - self.betas[1] ** self.t)

                p.value -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)