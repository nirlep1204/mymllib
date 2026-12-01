import copy
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from ..base import BaseEstimator
from ..metrics.scores import accuracy, r2
from mymllib.autograd import Tensor
from .optimizers import Adam, resolve_optimizer


class Network(BaseEstimator):
    """Neural Network powered by Tensor autograd."""

    def __init__(self, layers: List[Any]) -> None:
        self.layers = layers
        self.losses: List[float] = []
        self.val_losses: List[float] = []
        self.classes: Optional[np.ndarray] = None
        self.is_classifier = False

    def _set_training_mode(self, mode: bool) -> None:
        for layer in self.layers:
            if mode and hasattr(layer, "train"):
                layer.train()
            elif not mode and hasattr(layer, "eval"):
                layer.eval()
            elif hasattr(layer, "training"):
                layer.training = mode

    def _clear_graph_cache(self) -> None:
        """Drop temporary activation Tensor graphs so fitted Networks are lightweight and picklable."""
        for layer in self.layers:
            if hasattr(layer, "Z"):
                layer.Z = None
            if hasattr(layer, "A"):
                layer.A = None
            for p in (layer.parameters() if hasattr(layer, "parameters") else []):
                p.zero_grad()

    def _encode_targets(self, y: np.ndarray, loss: str) -> Tuple[np.ndarray, bool]:
        if loss == "cross_entropy":
            self.classes = np.unique(y)
            last_out = getattr(self.layers[-1], "out_size", None)
            if last_out == 1 and len(self.classes) <= 2:
                pos_cls = self.classes[-1]
                y_bin = np.where(y == pos_cls, 1.0, 0.0).reshape(-1, 1)
                return y_bin, True
            y_encoded = np.zeros((len(y), len(self.classes)), dtype=np.float64)
            for i, c in enumerate(self.classes):
                y_encoded[y == c, i] = 1.0
            return y_encoded, False

        y_arr = np.asarray(y, dtype=np.float64)
        return (y_arr.reshape(-1, 1) if y_arr.ndim == 1 else y_arr), False

    @staticmethod
    def _compute_loss(pred: Tensor, target: Tensor, loss: str, is_binary_ce: bool) -> Tensor:
        if loss == "cross_entropy":
            if is_binary_ce:
                pos = target * pred.log()
                neg = (1.0 - target) * (1.0 - pred).log()
                return (pos + neg).mean() * -1.0
            return (target * pred.log()).sum(axis=1).mean() * -1.0
        if loss == "mse":
            return ((pred - target) ** 2).mean()
        raise ValueError(f"Unknown loss: {loss}")

    def _forward(self, X: Tensor) -> Tensor:
        A = X
        for layer in self.layers:
            A = layer.forward(A)
        return A

    def fit(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Union[np.ndarray, pd.DataFrame, pd.Series],
        optimizer: Optional[Any] = None,
        loss: str = "cross_entropy",
        epochs: int = 100,
        batch_size: int = 32,
        validation_split: float = 0.0,
        val_data: Optional[Tuple[Any, Any]] = None,
        patience: Optional[int] = None,
        seed: Optional[int] = None,
    ) -> "Network":
        """Train the neural network with optional validation tracking and early stopping."""
        X_arr = np.asarray(X.values if isinstance(X, pd.DataFrame) else X, dtype=np.float64)
        y_arr = np.asarray(y.values if isinstance(y, (pd.DataFrame, pd.Series)) else y)

        if optimizer is None:
            opt: Any = Adam(lr=0.001)
        elif isinstance(optimizer, str):
            opt = resolve_optimizer(optimizer, lr=0.001)
        else:
            opt = optimizer

        rng = np.random.default_rng(seed)
        self.is_classifier = loss == "cross_entropy"
        y_train_all, is_binary_ce = self._encode_targets(y_arr, loss)

        X_val_arr: Optional[np.ndarray] = None
        y_val_arr: Optional[np.ndarray] = None

        if val_data is not None:
            Xv, yv = val_data
            X_val_arr = np.asarray(Xv.values if isinstance(Xv, pd.DataFrame) else Xv, dtype=np.float64)
            yv_raw = np.asarray(yv.values if isinstance(yv, (pd.DataFrame, pd.Series)) else yv)
            if loss == "cross_entropy":
                if is_binary_ce:
                    y_val_arr = np.where(yv_raw == self.classes[-1], 1.0, 0.0).reshape(-1, 1)  # type: ignore[index]
                else:
                    y_val_arr = np.column_stack([(yv_raw == c).astype(np.float64) for c in self.classes])  # type: ignore[union-attr]
            else:
                y_val_arr = yv_raw.reshape(-1, 1) if yv_raw.ndim == 1 else yv_raw.astype(np.float64)
            X_train, y_train = X_arr, y_train_all
        elif validation_split > 0.0 and len(X_arr) > 1:
            n_val = max(1, int(len(X_arr) * validation_split))
            perm = rng.permutation(len(X_arr))
            val_idx, tr_idx = perm[:n_val], perm[n_val:]
            X_val_arr, y_val_arr = X_arr[val_idx], y_train_all[val_idx]
            X_train, y_train = X_arr[tr_idx], y_train_all[tr_idx]
        else:
            X_train, y_train = X_arr, y_train_all

        n_samples = X_train.shape[0]
        self.losses = []
        self.val_losses = []
        t = 0
        best_val = np.inf
        best_weights: Optional[List[List[np.ndarray]]] = None
        wait = 0

        for _ in range(epochs):
            self._set_training_mode(True)
            indices = rng.permutation(n_samples)
            X_shuffled = X_train[indices]
            y_shuffled = y_train[indices]

            epoch_loss = 0.0
            n_batches = 0

            for i in range(0, n_samples, batch_size):
                X_batch = Tensor(X_shuffled[i : i + batch_size])
                y_batch = Tensor(y_shuffled[i : i + batch_size])

                for layer in self.layers:
                    for p in (layer.parameters() if hasattr(layer, "parameters") else [layer.W, layer.b]):
                        p.zero_grad()

                A = self._forward(X_batch)
                batch_loss = self._compute_loss(A, y_batch, loss, is_binary_ce)

                epoch_loss += float(batch_loss.data)
                n_batches += 1

                batch_loss.backward()

                t += 1
                for layer in self.layers:
                    opt.update(layer, t)

            self.losses.append(float(epoch_loss / max(1, n_batches)))

            if X_val_arr is not None and y_val_arr is not None:
                self._set_training_mode(False)
                val_out = self._forward(Tensor(X_val_arr))
                val_loss = float(self._compute_loss(val_out, Tensor(y_val_arr), loss, is_binary_ce).data)
                self.val_losses.append(val_loss)

                if patience is not None:
                    if val_loss < best_val:
                        best_val = val_loss
                        best_weights = [
                            [p.data.copy() for p in (lyr.parameters() if hasattr(lyr, "parameters") else [])]
                            for lyr in self.layers
                        ]
                        wait = 0
                    else:
                        wait += 1
                        if wait >= patience:
                            if best_weights is not None:
                                for lyr, saved in zip(self.layers, best_weights):
                                    for p, arr in zip(lyr.parameters(), saved):
                                        p.data = arr
                            break

        self._set_training_mode(False)
        self._clear_graph_cache()
        return self

    def __getstate__(self) -> Dict[str, Any]:
        state = copy.copy(self.__dict__)
        self._clear_graph_cache()
        return state

    def predict_proba(self, X: Union[np.ndarray, pd.DataFrame]) -> np.ndarray:
        """Predict probabilities for classification."""
        X_arr = np.asarray(X.values if isinstance(X, pd.DataFrame) else X, dtype=np.float64)
        self._set_training_mode(False)
        out = self._forward(Tensor(X_arr)).data
        self._clear_graph_cache()
        return out

    def predict(self, X: Union[np.ndarray, pd.DataFrame]) -> np.ndarray:
        """Predict classes or continuous values."""
        preds = self.predict_proba(X)

        if self.is_classifier:
            if preds.shape[1] == 1:
                idx = (preds >= 0.5).astype(int).ravel()
                return self.classes[np.clip(idx, 0, len(self.classes) - 1)]  # type: ignore[index, arg-type]
            idx = np.argmax(preds, axis=1)
            return self.classes[np.clip(idx, 0, len(self.classes) - 1)]  # type: ignore[index, arg-type]
        return preds.ravel() if preds.shape[1] == 1 else preds

    def score(self, X: Any, y: Any) -> float:
        """Return accuracy for classifiers or R^2 for regressors."""
        preds = self.predict(X)
        return accuracy(y, preds) if self.is_classifier else r2(y, preds)
