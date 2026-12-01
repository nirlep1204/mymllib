from collections import deque
from typing import Optional, Union

import numpy as np
import pandas as pd

from ..base import BaseEstimator


class DBSCAN(BaseEstimator):
    """Density-Based Spatial Clustering of Applications with Noise (noise labeled -1)."""

    def __init__(self, eps: float = 0.5, min_samples: int = 5) -> None:
        if eps <= 0:
            raise ValueError("eps must be greater than 0.")
        if min_samples < 1:
            raise ValueError("min_samples must be at least 1.")
        self.eps = float(eps)
        self.min_samples = int(min_samples)
        self.labels: Optional[np.ndarray] = None
        self.core_sample_indices_: Optional[np.ndarray] = None

    def fit(self, X: Union[np.ndarray, pd.DataFrame]) -> "DBSCAN":
        """Cluster samples in X based on density reachability."""
        X_arr = np.asarray(X.to_numpy() if isinstance(X, pd.DataFrame) else X, dtype=float)
        n = len(X_arr)
        labels = np.full(n, -1, dtype=int)
        if n == 0:
            self.labels = labels
            self.core_sample_indices_ = np.array([], dtype=int)
            return self

        sq = np.sum(X_arr ** 2, axis=1, keepdims=True)
        dists = np.sqrt(np.maximum(0.0, sq + sq.T - 2.0 * (X_arr @ X_arr.T)))
        neighbors = [np.flatnonzero(dists[i] <= self.eps) for i in range(n)]
        core_mask = np.array([len(nb) >= self.min_samples for nb in neighbors], dtype=bool)
        self.core_sample_indices_ = np.flatnonzero(core_mask)

        visited = np.zeros(n, dtype=bool)
        cluster_id = 0

        for i in range(n):
            if visited[i] or not core_mask[i]:
                visited[i] = True
                continue

            visited[i] = True
            labels[i] = cluster_id
            queue: deque = deque(neighbors[i].tolist())

            while queue:
                j = queue.popleft()
                if not visited[j]:
                    visited[j] = True
                    if core_mask[j]:
                        for nb in neighbors[j]:
                            if not visited[nb]:
                                queue.append(int(nb))
                if labels[j] == -1:
                    labels[j] = cluster_id

            cluster_id += 1

        self.labels = labels
        return self

    def fit_predict(self, X: Union[np.ndarray, pd.DataFrame]) -> np.ndarray:
        """Fit DBSCAN on X and return cluster labels."""
        self.fit(X)
        return self.labels  # type: ignore[return-value]
