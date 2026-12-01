from typing import Any, Dict, Iterable, List, Optional

import numpy as np

from ..base import BaseEstimator
from mymllib.autograd import Tensor


def _extract_params(target: Any) -> List[Tensor]:
    """Support layers with .parameters(), lists of Tensors, or legacy .W/.b layers."""
    if hasattr(target, "parameters"):
        return list(target.parameters())
    if isinstance(target, Iterable) and not isinstance(target, Tensor):
        return list(target)
    params: List[Tensor] = []
    if hasattr(target, "W"):
        params.append(target.W)
    if hasattr(target, "b"):
        params.append(target.b)
    return params


class SGD(BaseEstimator):
    """Stochastic Gradient Descent optimizer."""

    def __init__(self, lr: float = 0.01) -> None:
        self.lr = lr

    def update(self, layer: Any, t: Optional[int] = None) -> None:
        for p in _extract_params(layer):
            p.data -= self.lr * p.grad


class Momentum(BaseEstimator):
    """Momentum optimizer storing velocity internally per parameter."""

    def __init__(self, lr: float = 0.01, beta: float = 0.9) -> None:
        self.lr = lr
        self.beta = beta
        self._v: Dict[int, np.ndarray] = {}

    def update(self, layer: Any, t: Optional[int] = None) -> None:
        for p in _extract_params(layer):
            pid = id(p)
            v = self._v.get(pid)
            if v is None or v.shape != p.data.shape:
                v = np.zeros_like(p.data)
            v = self.beta * v + (1.0 - self.beta) * p.grad
            self._v[pid] = v
            p.data -= self.lr * v


class RMSProp(BaseEstimator):
    """RMSProp optimizer storing squared gradient cache internally per parameter."""

    def __init__(self, lr: float = 0.001, beta: float = 0.999, eps: float = 1e-8) -> None:
        self.lr = lr
        self.beta = beta
        self.eps = eps
        self._s: Dict[int, np.ndarray] = {}

    def update(self, layer: Any, t: Optional[int] = None) -> None:
        for p in _extract_params(layer):
            pid = id(p)
            s = self._s.get(pid)
            if s is None or s.shape != p.data.shape:
                s = np.zeros_like(p.data)
            s = self.beta * s + (1.0 - self.beta) * (p.grad ** 2)
            self._s[pid] = s
            p.data -= self.lr * p.grad / (np.sqrt(s) + self.eps)


class Adam(BaseEstimator):
    """Adam optimizer with bias-corrected moment estimates."""

    def __init__(self, lr: float = 0.001, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8) -> None:
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self._v: Dict[int, np.ndarray] = {}
        self._s: Dict[int, np.ndarray] = {}
        self._steps: Dict[int, int] = {}

    def update(self, layer: Any, t: Optional[int] = None) -> None:
        for p in _extract_params(layer):
            pid = id(p)
            v = self._v.get(pid)
            s = self._s.get(pid)
            if v is None or v.shape != p.data.shape:
                v = np.zeros_like(p.data)
            if s is None or s.shape != p.data.shape:
                s = np.zeros_like(p.data)
            step = t if t is not None else self._steps.get(pid, 0) + 1
            self._steps[pid] = step

            v = self.beta1 * v + (1.0 - self.beta1) * p.grad
            s = self.beta2 * s + (1.0 - self.beta2) * (p.grad ** 2)
            self._v[pid] = v
            self._s[pid] = s

            v_corr = v / (1.0 - self.beta1 ** step)
            s_corr = s / (1.0 - self.beta2 ** step)
            p.data -= self.lr * v_corr / (np.sqrt(s_corr) + self.eps)


class AdamW(Adam):
    """AdamW optimizer with decoupled L2 weight decay."""

    def __init__(
        self,
        lr: float = 0.001,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ) -> None:
        super().__init__(lr=lr, beta1=beta1, beta2=beta2, eps=eps)
        self.weight_decay = weight_decay

    def update(self, layer: Any, t: Optional[int] = None) -> None:
        if self.weight_decay > 0.0:
            for p in _extract_params(layer):
                # Skip 1D/bias row vectors when straightforward; decay matrix weights cleanly
                if p.data.ndim == 2 and p.data.shape[0] > 1:
                    p.data -= self.lr * self.weight_decay * p.data
        super().update(layer, t=t)
