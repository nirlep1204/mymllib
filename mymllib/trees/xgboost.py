from typing import Any, List, Optional, Union

import numpy as np
import pandas as pd

from ..base import BaseEstimator
from ..metrics.scores import accuracy, r2


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


class XGBoostNode:
    """Internal decision tree node for XGBoost."""

    def __init__(
        self,
        is_leaf: bool = False,
        value: Optional[float] = None,
        split_col: Optional[int] = None,
        split_val: Optional[float] = None,
        left: Optional["XGBoostNode"] = None,
        right: Optional["XGBoostNode"] = None,
    ) -> None:
        self.is_leaf = is_leaf
        self.value = value
        self.split_col = split_col
        self.split_val = split_val
        self.left = left
        self.right = right


class XGBoostTree:
    """Single XGBoost regression tree built using O(N log N) vectorized presorted splits."""

    def __init__(self, max_depth: int = 3, reg_lambda: float = 1.0, gamma: float = 0.0) -> None:
        self.max_depth = max_depth
        self.reg_lambda = reg_lambda
        self.gamma = gamma
        self.root: Optional[XGBoostNode] = None

    def _calc_weight(self, g: np.ndarray, h: np.ndarray) -> float:
        return float(-np.sum(g) / (np.sum(h) + self.reg_lambda))

    def _build_tree(self, X: np.ndarray, g: np.ndarray, h: np.ndarray, depth: int) -> XGBoostNode:
        if depth >= self.max_depth or len(X) < 2:
            return XGBoostNode(is_leaf=True, value=self._calc_weight(g, h))

        best_gain = 0.0
        best_col: Optional[int] = None
        best_val: Optional[float] = None

        G_total = float(np.sum(g))
        H_total = float(np.sum(h))
        parent_term = (G_total ** 2) / (H_total + self.reg_lambda)
        n_features = X.shape[1]

        for col in range(n_features):
            x_col = X[:, col]
            order = np.argsort(x_col, kind="mergesort")
            x_sorted = x_col[order]
            valid = x_sorted[:-1] != x_sorted[1:]
            if not np.any(valid):
                continue

            G_L = np.cumsum(g[order])[:-1][valid]
            H_L = np.cumsum(h[order])[:-1][valid]
            G_R = G_total - G_L
            H_R = H_total - H_L

            gains = 0.5 * (
                (G_L ** 2) / (H_L + self.reg_lambda)
                + (G_R ** 2) / (H_R + self.reg_lambda)
                - parent_term
            ) - self.gamma

            pos = int(np.argmax(gains))
            gain = float(gains[pos])
            if gain > best_gain:
                split_idx = int(np.flatnonzero(valid)[pos])
                best_gain = gain
                best_col = col
                best_val = float(0.5 * (x_sorted[split_idx] + x_sorted[split_idx + 1]))

        if best_gain > 0.0 and best_col is not None and best_val is not None:
            left_mask = X[:, best_col] <= best_val
            right_mask = ~left_mask
            if np.any(left_mask) and np.any(right_mask):
                left = self._build_tree(X[left_mask], g[left_mask], h[left_mask], depth + 1)
                right = self._build_tree(X[right_mask], g[right_mask], h[right_mask], depth + 1)
                return XGBoostNode(is_leaf=False, split_col=best_col, split_val=best_val, left=left, right=right)

        return XGBoostNode(is_leaf=True, value=self._calc_weight(g, h))

    def fit(self, X: np.ndarray, g: np.ndarray, h: np.ndarray) -> "XGBoostTree":
        self.root = self._build_tree(X, g, h, 0)
        return self

    def _predict_row(self, x: np.ndarray, node: Optional[XGBoostNode]) -> float:
        while node is not None and not node.is_leaf:
            if x[node.split_col] <= node.split_val:  # type: ignore[index, operator]
                node = node.left
            else:
                node = node.right
        return float(node.value)  # type: ignore[union-attr, arg-type]

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.array([self._predict_row(x, self.root) for x in X], dtype=float)


class XGBoost(BaseEstimator):
    """XGBoost for regression, binary classification, and multiclass classification."""

    def __init__(
        self,
        n_rounds: int = 100,
        lr: float = 0.1,
        max_depth: int = 3,
        reg_lambda: float = 1.0,
        gamma: float = 0.0,
        task: str = "regress",
    ) -> None:
        self.n_rounds = n_rounds
        self.lr = lr
        self.max_depth = max_depth
        self.reg_lambda = reg_lambda
        self.gamma = gamma
        self.task = task
        self.trees: List[Any] = []
        self.initial_pred: Any = 0.0
        self.classes: Optional[np.ndarray] = None

    def fit(self, X: Union[pd.DataFrame, np.ndarray], y: Union[pd.Series, pd.DataFrame, np.ndarray]) -> "XGBoost":
        X_arr = np.asarray(X.values if isinstance(X, pd.DataFrame) else X, dtype=float)
        y_arr = np.asarray(y.values if isinstance(y, (pd.Series, pd.DataFrame)) else y).ravel()
        self.trees = []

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

                for _ in range(self.n_rounds):
                    p_i = 1.0 / (1.0 + np.exp(-np.clip(F, -500, 500)))
                    g = p_i - y_bin
                    h = np.maximum(p_i * (1.0 - p_i), 1e-10)
                    tree = XGBoostTree(self.max_depth, self.reg_lambda, self.gamma).fit(X_arr, g, h)
                    self.trees.append(tree)
                    F += self.lr * tree.predict(X_arr)
            else:
                Y_oh = np.column_stack([(y_arr == c).astype(float) for c in self.classes])
                priors = np.clip(np.mean(Y_oh, axis=0), 1e-10, 1.0)
                self.initial_pred = np.log(priors)
                F = np.tile(self.initial_pred, (len(y_arr), 1))

                for _ in range(self.n_rounds):
                    probs = _softmax(F)
                    round_trees: List[XGBoostTree] = []
                    for k in range(n_classes):
                        g_k = probs[:, k] - Y_oh[:, k]
                        h_k = np.maximum(2.0 * probs[:, k] * (1.0 - probs[:, k]), 1e-10)
                        tree = XGBoostTree(self.max_depth, self.reg_lambda, self.gamma).fit(X_arr, g_k, h_k)
                        round_trees.append(tree)
                        F[:, k] += self.lr * tree.predict(X_arr)
                    self.trees.append(round_trees)
        else:
            y_float = y_arr.astype(float)
            self.initial_pred = float(np.mean(y_float))
            F = np.full(len(y_float), self.initial_pred, dtype=float)

            for _ in range(self.n_rounds):
                g = F - y_float
                h = np.ones_like(y_float)
                tree = XGBoostTree(self.max_depth, self.reg_lambda, self.gamma).fit(X_arr, g, h)
                self.trees.append(tree)
                F += self.lr * tree.predict(X_arr)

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
            for tree in self.trees:
                F += self.lr * tree.predict(X_arr)
            return 1.0 / (1.0 + np.exp(-np.clip(F, -500, 500)))

        F = np.tile(self.initial_pred, (len(X_arr), 1))
        for round_trees in self.trees:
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
        for tree in self.trees:
            F += self.lr * tree.predict(X_arr)
        return pd.Series(F, index=X.index) if isinstance(X, pd.DataFrame) else F

    def score(self, X: Any, y: Any) -> float:
        """Return accuracy for classification or R^2 for regression."""
        preds = self.predict(X)
        return accuracy(y, preds) if self.task == "classify" else r2(y, preds)
