from typing import Any, List, Optional, Union

import numpy as np
import pandas as pd

from ..base import BaseEstimator, ClassifierMixin
from .tree import Tree


class AdaBoost(BaseEstimator, ClassifierMixin):
    """AdaBoost SAMME classifier using decision stumps."""

    def __init__(self, n_rounds: int = 50, lr: float = 1.0, seed: Optional[int] = None) -> None:
        self.n_rounds = n_rounds
        self.lr = lr
        self.seed = seed
        self.estimators: List[Any] = []
        self.estimator_weights: List[float] = []
        self.classes: Optional[np.ndarray] = None

    def fit(self, X: Union[pd.DataFrame, np.ndarray], y: Union[pd.Series, pd.DataFrame, np.ndarray]) -> "AdaBoost":
        X_arr = np.asarray(X.values if isinstance(X, pd.DataFrame) else X)
        y_arr = np.asarray(y.values if isinstance(y, (pd.Series, pd.DataFrame)) else y).ravel()

        self.classes = np.unique(y_arr)
        K = max(2, len(self.classes))
        m = len(X_arr)
        w = np.ones(m) / m
        rng = np.random.default_rng(self.seed)
        self.estimators = []
        self.estimator_weights = []

        for _ in range(self.n_rounds):
            indices = rng.choice(m, size=m, p=w, replace=True)
            stump = Tree(max_depth=1, task="classify")
            stump.fit(X_arr[indices], y_arr[indices], classes=self.classes)

            pred = stump.predict(X_arr)
            incorrect = pred != y_arr
            err = float(np.sum(w[incorrect]) / np.sum(w))

            if err >= 1 - 1 / K or err == 0:
                if err == 0:
                    alpha = float(self.lr * (np.log((1 - err) / (err + 1e-10)) + np.log(K - 1)))
                    self.estimators.append(stump)
                    self.estimator_weights.append(alpha)
                break

            alpha = float(self.lr * (np.log((1 - err) / (err + 1e-10)) + np.log(K - 1)))
            w = w * np.exp(alpha * incorrect)
            w = w / np.sum(w)

            self.estimators.append(stump)
            self.estimator_weights.append(alpha)

        return self

    def predict(self, X: Union[pd.DataFrame, np.ndarray]) -> Union[pd.Series, np.ndarray]:
        assert self.classes is not None
        X_arr = np.asarray(X.values if isinstance(X, pd.DataFrame) else X)
        n = len(X_arr)
        scores = np.zeros((n, len(self.classes)), dtype=float)

        for stump, alpha in zip(self.estimators, self.estimator_weights):
            pred = stump.predict(X_arr)
            for i, c in enumerate(self.classes):
                scores[pred == c, i] += alpha

        preds = self.classes[np.argmax(scores, axis=1)]
        if isinstance(X, pd.DataFrame):
            return pd.Series(preds, index=X.index)
        return preds
