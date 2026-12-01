from typing import List, Optional, Union

import numpy as np

from mymllib.autograd import Tensor


class Layer:
    """Base neural network layer with train/eval mode and parameter discovery."""

    training: bool = True

    def parameters(self) -> List[Tensor]:
        return []

    def train(self) -> "Layer":
        self.training = True
        return self

    def eval(self) -> "Layer":
        self.training = False
        return self


class Dense(Layer):
    """Fully connected layer using Tensor autograd engine."""

    def __init__(
        self,
        in_size: int,
        out_size: int,
        activation: Optional[str] = "relu",
        seed: Optional[int] = None,
    ) -> None:
        self.in_size = in_size
        self.out_size = out_size
        self.activation = activation
        self.seed = seed
        self.training = True

        rng = np.random.default_rng(seed)
        if activation == "relu":
            W_data = rng.standard_normal((in_size, out_size)) * np.sqrt(2.0 / in_size)
        else:
            W_data = rng.standard_normal((in_size, out_size)) * np.sqrt(2.0 / (in_size + out_size))
        b_data = np.zeros((1, out_size))

        self.W = Tensor(W_data, label="W")
        self.b = Tensor(b_data, label="b")
        self.Z: Optional[Tensor] = None
        self.A: Optional[Tensor] = None

    def parameters(self) -> List[Tensor]:
        return [self.W, self.b]

    def _act(self, Z: Tensor) -> Tensor:
        if self.activation == "relu":
            return Z.relu()
        if self.activation == "sigmoid":
            return Z.sigmoid()
        if self.activation == "tanh":
            return Z.tanh()
        if self.activation == "softmax":
            m = Z.max(axis=1, keepdims=True)
            exp_Z = (Z - m).exp()
            return exp_Z / exp_Z.sum(axis=1, keepdims=True)
        if self.activation in ("linear", None):
            return Z
        raise ValueError(f"Unknown activation: {self.activation}")

    def forward(self, X: Union[np.ndarray, Tensor]) -> Tensor:
        """Forward pass."""
        if not isinstance(X, Tensor):
            X = Tensor(X)
        self.Z = X @ self.W + self.b
        self.A = self._act(self.Z)
        return self.A


class Dropout(Layer):
    """Inverted dropout layer (active in train mode, identity in eval mode)."""

    def __init__(self, p: float = 0.5, seed: Optional[int] = None) -> None:
        if not 0.0 <= p < 1.0:
            raise ValueError(f"Dropout probability p must be in [0, 1), got {p}.")
        self.p = float(p)
        self.seed = seed
        self.training = True
        self._rng = np.random.default_rng(seed)

    def forward(self, X: Union[np.ndarray, Tensor]) -> Tensor:
        if not isinstance(X, Tensor):
            X = Tensor(X)
        if not self.training or self.p == 0.0:
            return X
        keep_prob = 1.0 - self.p
        mask = (self._rng.random(X.shape) < keep_prob).astype(np.float64) / keep_prob
        return X * Tensor(mask)


class BatchNorm(Layer):
    """1D Batch Normalization powered by Tensor autograd."""

    def __init__(self, num_features: int, eps: float = 1e-5, momentum: float = 0.9) -> None:
        self.num_features = int(num_features)
        self.eps = float(eps)
        self.momentum = float(momentum)
        self.training = True

        self.gamma = Tensor(np.ones((1, self.num_features)), label="gamma")
        self.beta = Tensor(np.zeros((1, self.num_features)), label="beta")
        self.running_mean = np.zeros((1, self.num_features), dtype=np.float64)
        self.running_var = np.ones((1, self.num_features), dtype=np.float64)

    def parameters(self) -> List[Tensor]:
        return [self.gamma, self.beta]

    def forward(self, X: Union[np.ndarray, Tensor]) -> Tensor:
        if not isinstance(X, Tensor):
            X = Tensor(X)

        if self.training and X.shape[0] > 1:
            mean = X.mean(axis=0, keepdims=True)
            diff = X - mean
            var = (diff ** 2).mean(axis=0, keepdims=True)

            self.running_mean = self.momentum * self.running_mean + (1.0 - self.momentum) * mean.data
            self.running_var = self.momentum * self.running_var + (1.0 - self.momentum) * var.data

            x_norm = diff / (var + self.eps).sqrt()
        else:
            r_mean = Tensor(self.running_mean)
            r_std = np.sqrt(self.running_var + self.eps)
            x_norm = (X - r_mean) / Tensor(r_std)

        return x_norm * self.gamma + self.beta
