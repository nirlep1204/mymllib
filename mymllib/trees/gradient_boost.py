from typing import Any, List, Optional, Union

import numpy as np
import pandas as pd

from ..base import BaseEstimator
from ..metrics.scores import accuracy, r2
from .tree import Tree


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


class GradientBoost(BaseEstimator):
    """Gradient Boosting for regression, binary classification, and multiclass classification."""

    def __init__(
        self,
        n_rounds: int = 100,
        lr: float = 0.1,
        max_depth: int = 3,
        task: str = "regress",
        seed: Optional[int] = None,
    ) -> None:
        self.n_rounds = n_rounds
        self.lr = lr
        self.max_depth = max_depth
        self.task = task
        self.seed = seed
        self.estimators: List[Any] = []
        self.initial_pred: Any = None
        self.classes: Optional[np.ndarray] = None

    def fit(self, X: Union[pd.DataFrame, np.ndarray], y: Union[pd.Series, pd.DataFrame, np.ndarray]) -> "GradientBoost":
        X_arr = np.asarray(X.values if isinstance(X, pd.DataFrame) else X, dtype=float)
        y_arr = np.asarray(y.values if isinstance(y, (pd.Series, pd.DataFrame)) else y).ravel()
        self.estimators = []

        if self.task == "classify":
            self.classes = np.unique(y_arr)
            n_classes = len(self.classes)
            if n_classes == 1:
                self.initial_pred = 0.0
                return self

            if n_classes == 2:
                y_bin = np.where(y_arr == self.classes[1], 1.0, 0.0)
                p = float(np.clip(np.mean(y_bin), 1e-10, 1 - 1e-10))
                self.initial_pred = float(np.log(p / (1.0 - p)))
                F = np.full(len(y_bin), self.initial_pred, dtype=float)

                for i in range(self.n_rounds):
                    p_i = 1.0 / (1.0 + np.exp(-np.clip(F, -500, 500)))
                    r = y_bin - p_i
                    tree_seed = None if self.seed is None else self.seed + i
                    tree = Tree(max_depth=self.max_depth, task="regress", seed=tree_seed).fit(X_arr, r)
                    self.estimators.append(tree)
                    F = F + self.lr * tree.predict(X_arr)
            else:
                # Multiclass softmax boosting: K trees per round
                Y_oh = np.column_stack([(y_arr == c).astype(float) for c in self.classes])
                priors = np.clip(np.mean(Y_oh, axis=0), 1e-10, 1.0)
                self.initial_pred = np.log(priors)
                F = np.tile(self.initial_pred, (len(y_arr), 1))

                for i in range(self.n_rounds):
                    probs = _softmax(F)
                    round_trees: List[Tree] = []
                    for k in range(n_classes):
                        r_k = Y_oh[:, k] - probs[:, k]
                        tree_seed = None if self.seed is None else self.seed + i * n_classes + k
                        tree = Tree(max_depth=self.max_depth, task="regress", seed=tree_seed).fit(X_arr, r_k)
                        round_trees.append(tree)
                        F[:, k] += self.lr * tree.predict(X_arr)
                    self.estimators.append(round_trees)
        else:
            y_float = y_arr.astype(float)
            self.initial_pred = float(np.mean(y_float))
            F = np.full(len(y_float), self.initial_pred, dtype=float)

            for i in range(self.n_rounds):
                r = y_float - F
                tree_seed = None if self.seed is None else self.seed + i
                tree = Tree(max_depth=self.max_depth, task="regress", seed=tree_seed).fit(X_arr, r)
                self.estimators.append(tree)
                F = F + self.lr * tree.predict(X_arr)

        return self

    def predict_proba(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        if self.task != "classify":
            raise ValueError("predict_proba is only for classification")

        X_arr = np.asarray(X.values if isinstance(X, pd.DataFrame) else X, dtype=float)
        n_classes = len(self.classes)  # type: ignore[arg-type]
        if n_classes == 1:
            return np.ones(len(X_arr), dtype=float)

        if n_classes == 2:
            F = np.full(len(X_arr), self.initial_pred, dtype=float)
            for tree in self.estimators:
                F = F + self.lr * tree.predict(X_arr)
            return 1.0 / (1.0 + np.exp(-np.clip(F, -500, 500)))

        F = np.tile(self.initial_pred, (len(X_arr), 1))
        for round_trees in self.estimators:
            for k, tree in enumerate(round_trees):
                F[:, k] += self.lr * tree.predict(X_arr)
        return _softmax(F)

    def predict(self, X: Union[pd.DataFrame, np.ndarray]) -> Union[pd.Series, np.ndarray]:
        X_arr = np.asarray(X.values if isinstance(X, pd.DataFrame) else X, dtype=float)
        if self.task == "classify":
            assert self.classes is not None
            n_classes = len(self.classes)
            preds: np.ndarray
            if n_classes == 1:
                preds = np.full(len(X_arr), self.classes[0])
            elif n_classes == 2:
                p = self.predict_proba(X_arr)
                preds = np.where(p >= 0.5, self.classes[1], self.classes[0])
            else:
                probs = self.predict_proba(X_arr)
                preds = self.classes[np.argmax(probs, axis=1)]
            return pd.Series(preds, index=X.index) if isinstance(X, pd.DataFrame) else preds

        F = np.full(len(X_arr), self.initial_pred, dtype=float)
        for tree in self.estimators:
            F = F + self.lr * tree.predict(X_arr)
        return pd.Series(F, index=X.index) if isinstance(X, pd.DataFrame) else F

    def score(self, X: Any, y: Any) -> float:
        """Return accuracy for classification or R^2 for regression."""
        preds = self.predict(X)
        return accuracy(y, preds) if self.task == "classify" else r2(y, preds)
