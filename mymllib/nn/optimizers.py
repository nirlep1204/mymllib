import copy
from typing import Any, Dict, Iterable, List, Optional, Type, Union

import numpy as np

from ..base import BaseEstimator
from mymllib.autograd import Tensor


def _extract_params(target: Any) -> List[Tensor]:
    """Support layers with .parameters(), iterables of Tensors, or .W/.b layers."""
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


class _BaseOptimizer(BaseEstimator):
    """Shared base for array and Tensor parameter optimizers."""

    def __init__(self, lr: float = 0.01) -> None:
        self.lr = lr
        self._init_state()

    def _init_state(self) -> None:
        self._steps: Dict[int, int] = {}

    def reset(self) -> None:
        """Clear accumulated optimizer state (moments/steps)."""
        self._init_state()

    def _next_step(self, pid: int, t: Optional[int]) -> int:
        step = t if t is not None else self._steps.get(pid, 0) + 1
        self._steps[pid] = step
        return step

    def _step_array(self, pid: int, data: np.ndarray, grad: np.ndarray, step: int) -> None:
        raise NotImplementedError

    def step_array(self, data: np.ndarray, grad: np.ndarray, t: Optional[int] = None) -> None:
        """Update a raw NumPy parameter array in-place using its gradient."""
        pid = id(data)
        step = self._next_step(pid, t)
        self._step_array(pid, data, grad, step)

    def update(self, layer: Any, t: Optional[int] = None) -> None:
        """Update all parameters of a layer or parameter list in-place."""
        for p in _extract_params(layer):
            self.step_array(p.data, p.grad, t=t)


class SGD(_BaseOptimizer):
    """Gradient Descent / Stochastic Gradient Descent (GD / SGD)."""

    def __init__(self, lr: float = 0.01) -> None:
        self.lr = lr
        self._init_state()

    def _step_array(self, pid: int, data: np.ndarray, grad: np.ndarray, step: int) -> None:
        data -= self.lr * grad


GD = SGD


class Momentum(_BaseOptimizer):
    """Classical Polyak Momentum optimizer."""

    def __init__(self, lr: float = 0.01, beta: float = 0.9) -> None:
        self.lr = lr
        self.beta = beta
        self._init_state()

    def _init_state(self) -> None:
        super()._init_state()
        self._v: Dict[int, np.ndarray] = {}

    def _step_array(self, pid: int, data: np.ndarray, grad: np.ndarray, step: int) -> None:
        v = self._v.get(pid)
        if v is None or v.shape != data.shape:
            v = np.zeros_like(data)
        v = self.beta * v + (1.0 - self.beta) * grad
        self._v[pid] = v
        data -= self.lr * v


class NAG(_BaseOptimizer):
    """Nesterov Accelerated Gradient (Nesterov Momentum)."""

    def __init__(self, lr: float = 0.01, beta: float = 0.9) -> None:
        self.lr = lr
        self.beta = beta
        self._init_state()

    def _init_state(self) -> None:
        super()._init_state()
        self._v: Dict[int, np.ndarray] = {}

    def _step_array(self, pid: int, data: np.ndarray, grad: np.ndarray, step: int) -> None:
        v = self._v.get(pid)
        if v is None or v.shape != data.shape:
            v = np.zeros_like(data)
        v = self.beta * v + grad
        self._v[pid] = v
        data -= self.lr * (grad + self.beta * v)


Nesterov = NAG


class Adagrad(_BaseOptimizer):
    """Adaptive Gradient Algorithm (per-parameter adaptive learning rates)."""

    def __init__(self, lr: float = 0.01, eps: float = 1e-8) -> None:
        self.lr = lr
        self.eps = eps
        self._init_state()

    def _init_state(self) -> None:
        super()._init_state()
        self._g2: Dict[int, np.ndarray] = {}

    def _step_array(self, pid: int, data: np.ndarray, grad: np.ndarray, step: int) -> None:
        g2 = self._g2.get(pid)
        if g2 is None or g2.shape != data.shape:
            g2 = np.zeros_like(data)
        g2 = g2 + (grad ** 2)
        self._g2[pid] = g2
        data -= self.lr * grad / (np.sqrt(g2) + self.eps)


class Adadelta(_BaseOptimizer):
    """Adadelta adaptive optimizer (resolves Adagrad's monotonic learning-rate decay)."""

    def __init__(self, lr: float = 1.0, rho: float = 0.95, eps: float = 1e-6) -> None:
        self.lr = lr
        self.rho = rho
        self.eps = eps
        self._init_state()

    def _init_state(self) -> None:
        super()._init_state()
        self._eg2: Dict[int, np.ndarray] = {}
        self._ed2: Dict[int, np.ndarray] = {}

    def _step_array(self, pid: int, data: np.ndarray, grad: np.ndarray, step: int) -> None:
        eg2 = self._eg2.get(pid)
        ed2 = self._ed2.get(pid)
        if eg2 is None or eg2.shape != data.shape:
            eg2 = np.zeros_like(data)
        if ed2 is None or ed2.shape != data.shape:
            ed2 = np.zeros_like(data)

        eg2 = self.rho * eg2 + (1.0 - self.rho) * (grad ** 2)
        delta = -(np.sqrt(ed2 + self.eps) / np.sqrt(eg2 + self.eps)) * grad
        ed2 = self.rho * ed2 + (1.0 - self.rho) * (delta ** 2)

        self._eg2[pid] = eg2
        self._ed2[pid] = ed2
        data += self.lr * delta


class RMSProp(_BaseOptimizer):
    """RMSProp optimizer using exponentially decaying squared gradients."""

    def __init__(self, lr: float = 0.001, beta: float = 0.999, eps: float = 1e-8) -> None:
        self.lr = lr
        self.beta = beta
        self.eps = eps
        self._init_state()

    def _init_state(self) -> None:
        super()._init_state()
        self._s: Dict[int, np.ndarray] = {}

    def _step_array(self, pid: int, data: np.ndarray, grad: np.ndarray, step: int) -> None:
        s = self._s.get(pid)
        if s is None or s.shape != data.shape:
            s = np.zeros_like(data)
        s = self.beta * s + (1.0 - self.beta) * (grad ** 2)
        self._s[pid] = s
        data -= self.lr * grad / (np.sqrt(s) + self.eps)


class Adam(_BaseOptimizer):
    """Adam optimizer combining bias-corrected 1st and 2nd gradient moments."""

    def __init__(self, lr: float = 0.001, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8) -> None:
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self._init_state()

    def _init_state(self) -> None:
        super()._init_state()
        self._v: Dict[int, np.ndarray] = {}
        self._s: Dict[int, np.ndarray] = {}

    def _step_array(self, pid: int, data: np.ndarray, grad: np.ndarray, step: int) -> None:
        v = self._v.get(pid)
        s = self._s.get(pid)
        if v is None or v.shape != data.shape:
            v = np.zeros_like(data)
        if s is None or s.shape != data.shape:
            s = np.zeros_like(data)

        v = self.beta1 * v + (1.0 - self.beta1) * grad
        s = self.beta2 * s + (1.0 - self.beta2) * (grad ** 2)
        self._v[pid] = v
        self._s[pid] = s

        v_corr = v / (1.0 - self.beta1 ** step)
        s_corr = s / (1.0 - self.beta2 ** step)
        data -= self.lr * v_corr / (np.sqrt(s_corr) + self.eps)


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

    def _step_array(self, pid: int, data: np.ndarray, grad: np.ndarray, step: int) -> None:
        if self.weight_decay > 0.0 and data.ndim == 2 and data.shape[0] > 1:
            data -= self.lr * self.weight_decay * data
        super()._step_array(pid, data, grad, step)


class Adamax(_BaseOptimizer):
    """Adamax optimizer (Adam variant using the L-infinity norm)."""

    def __init__(self, lr: float = 0.002, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8) -> None:
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self._init_state()

    def _init_state(self) -> None:
        super()._init_state()
        self._v: Dict[int, np.ndarray] = {}
        self._u: Dict[int, np.ndarray] = {}

    def _step_array(self, pid: int, data: np.ndarray, grad: np.ndarray, step: int) -> None:
        v = self._v.get(pid)
        u = self._u.get(pid)
        if v is None or v.shape != data.shape:
            v = np.zeros_like(data)
        if u is None or u.shape != data.shape:
            u = np.zeros_like(data)

        v = self.beta1 * v + (1.0 - self.beta1) * grad
        u = np.maximum(self.beta2 * u, np.abs(grad))
        self._v[pid] = v
        self._u[pid] = u

        data -= (self.lr / (1.0 - self.beta1 ** step)) * v / (u + self.eps)


class Nadam(Adam):
    """Nadam optimizer (Adam with Nesterov Accelerated Gradient lookahead)."""

    def __init__(self, lr: float = 0.002, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8) -> None:
        super().__init__(lr=lr, beta1=beta1, beta2=beta2, eps=eps)

    def _step_array(self, pid: int, data: np.ndarray, grad: np.ndarray, step: int) -> None:
        v = self._v.get(pid)
        s = self._s.get(pid)
        if v is None or v.shape != data.shape:
            v = np.zeros_like(data)
        if s is None or s.shape != data.shape:
            s = np.zeros_like(data)

        v = self.beta1 * v + (1.0 - self.beta1) * grad
        s = self.beta2 * s + (1.0 - self.beta2) * (grad ** 2)
        self._v[pid] = v
        self._s[pid] = s

        v_corr = v / (1.0 - self.beta1 ** step)
        s_corr = s / (1.0 - self.beta2 ** step)
        m_nesterov = self.beta1 * v_corr + ((1.0 - self.beta1) / (1.0 - self.beta1 ** step)) * grad
        data -= self.lr * m_nesterov / (np.sqrt(s_corr) + self.eps)


OPTIMIZER_REGISTRY: Dict[str, Type[_BaseOptimizer]] = {
    "gd": SGD,
    "sgd": SGD,
    "momentum": Momentum,
    "nag": NAG,
    "nesterov": NAG,
    "adagrad": Adagrad,
    "adadelta": Adadelta,
    "rmsprop": RMSProp,
    "adam": Adam,
    "adamw": AdamW,
    "adamax": Adamax,
    "nadam": Nadam,
}


def resolve_optimizer(
    optimizer: Union[str, Any, None],
    lr: Optional[float] = None,
    default: str = "sgd",
) -> Any:
    """Resolve None, string name, or optimizer instance into a fresh optimizer."""
    if optimizer is None:
        cls = OPTIMIZER_REGISTRY[default.lower()]
        return cls(lr=lr) if lr is not None else cls()
    if isinstance(optimizer, str):
        key = optimizer.strip("'\" \t\r\n").lower()
        if key not in OPTIMIZER_REGISTRY:
            raise ValueError(f"Unknown optimizer {optimizer!r}. Valid options: {sorted(OPTIMIZER_REGISTRY)}.")
        cls = OPTIMIZER_REGISTRY[key]
        return cls(lr=lr) if lr is not None else cls()
    cloned = copy.deepcopy(optimizer)
    if hasattr(cloned, "reset"):
        cloned.reset()
    return cloned
