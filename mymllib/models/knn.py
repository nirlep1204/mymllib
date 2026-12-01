from typing import Any, Union

import numpy as np

from ..base import BaseEstimator
from ..metrics.scores import accuracy, r2


class KNN(BaseEstimator):
    def __init__(self, k: int = 5, task: str = "classify", weights: str = "uniform") -> None:
        """K-Nearest Neighbors supporting 'uniform' and 'distance' weighting."""
        if k <= 0:
            raise ValueError("k must be greater than 0.")
        if task not in ("classify", "regress"):
            raise ValueError("task must be 'classify' or 'regress'.")
        if weights not in ("uniform", "distance"):
            raise ValueError("weights must be 'uniform' or 'distance'.")

        self.k = k
        self.task = task
        self.weights = weights

    def fit(self, X: Union[np.ndarray, Any], y: Union[np.ndarray, Any]) -> "KNN":
        """Store the training data."""
        self.X_train = np.asarray(X, dtype=float)
        self.y_train = np.asarray(y).ravel()

        if self.X_train.shape[0] != self.y_train.shape[0]:
            raise ValueError("X and y must have the same number of rows.")

        return self

    def predict(self, X: Union[np.ndarray, Any]) -> np.ndarray:
        """Predict labels or values for X."""
        X_arr = np.asarray(X, dtype=float)

        # Efficient squared distance calculation: ||a-b||^2 = ||a||^2 + ||b||^2 - 2a.b
        X_sq = np.sum(X_arr ** 2, axis=1, keepdims=True)
        train_sq = np.sum(self.X_train ** 2, axis=1)
        dot = X_arr @ self.X_train.T
        dists_sq = np.maximum(X_sq + train_sq - 2 * dot, 0.0)

        n_samples = X_arr.shape[0]
        preds = np.zeros(n_samples, dtype=self.y_train.dtype)
        k = min(self.k, self.X_train.shape[0])
        nn_idx = np.argpartition(dists_sq, k - 1, axis=1)[:, :k]

        for i in range(n_samples):
            idx_i = nn_idx[i]
            k_nearest_y = self.y_train[idx_i]

            if self.weights == "distance":
                d_i = np.sqrt(dists_sq[i, idx_i])
                if np.any(d_i == 0):
                    w = (d_i == 0).astype(float)
                else:
                    w = 1.0 / d_i
            else:
                w = np.ones(k, dtype=float)

            if self.task == "classify":
                labels = np.unique(k_nearest_y)
                scores = np.array([np.sum(w[k_nearest_y == lbl]) for lbl in labels])
                max_score = np.max(scores)
                candidates = labels[scores == max_score]
                preds[i] = np.min(candidates)
            else:
                preds[i] = np.sum(w * k_nearest_y) / np.sum(w)

        return preds

    def score(self, X: Any, y: Any) -> float:
        """Return accuracy for classification or R^2 for regression."""
        preds = self.predict(X)
        return accuracy(y, preds) if self.task == "classify" else r2(y, preds)
