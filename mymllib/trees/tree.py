from typing import Any, Optional, Tuple, Union

import numpy as np
import pandas as pd

from ..base import BaseEstimator
from ..metrics.scores import accuracy, r2


class Node:
    def __init__(
        self,
        feature: Optional[int] = None,
        threshold: Optional[float] = None,
        left: Optional["Node"] = None,
        right: Optional["Node"] = None,
        value: Optional[Any] = None,
    ) -> None:
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value

    def is_leaf(self) -> bool:
        return self.value is not None


class Tree(BaseEstimator):
    def __init__(
        self,
        task: str = "classify",
        max_depth: int = 10,
        min_samples_split: int = 2,
        min_impurity_decrease: float = 1e-7,
        max_features: Union[str, float, int, None] = None,
        criterion: str = "gini",
        seed: Optional[int] = None,
    ) -> None:
        if task not in ("classify", "regress"):
            raise ValueError("task must be 'classify' or 'regress'.")
        if criterion not in ("gini", "entropy"):
            raise ValueError("criterion must be 'gini' or 'entropy'.")
        self.task = task
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_impurity_decrease = min_impurity_decrease
        self.max_features = max_features
        self.criterion = criterion
        self.seed = seed
        self.root: Optional[Node] = None
        self.classes: Optional[np.ndarray] = None
        self._rng: np.random.Generator = np.random.default_rng(seed)
        self.feature_importances_: Optional[np.ndarray] = None

    def fit(
        self,
        X: Union[pd.DataFrame, pd.Series, np.ndarray],
        y: Union[pd.DataFrame, pd.Series, np.ndarray],
        classes: Optional[np.ndarray] = None,
    ) -> "Tree":
        """Build decision tree recursively using O(N log N) presorted splits."""
        if isinstance(X, (pd.DataFrame, pd.Series)):
            X_arr = X.values
        else:
            X_arr = X
        if isinstance(y, (pd.DataFrame, pd.Series)):
            y_arr = y.values
        else:
            y_arr = y

        X_np = np.asarray(X_arr, dtype=float)
        y_np = np.asarray(y_arr).ravel()
        self._rng = np.random.default_rng(self.seed)

        if self.task == "classify":
            self.classes = np.asarray(classes) if classes is not None else np.unique(y_np)
            # Map labels to compact [0..K-1] integer indices once for vectorized bincount/cumsum splits
            class_map = {c: i for i, c in enumerate(self.classes)}
            y_target = np.array([class_map[val] for val in y_np], dtype=int)
        else:
            y_target = y_np.astype(float)

        self.n_features = X_np.shape[1]
        self.feature_importances_ = np.zeros(self.n_features)
        self.root = self._build_tree(X_np, y_target, depth=0)

        total_imp = np.sum(self.feature_importances_)
        if total_imp > 0:
            self.feature_importances_ /= total_imp

        return self

    def _build_tree(self, X: np.ndarray, y: np.ndarray, depth: int) -> Node:
        n_samples, n_features = X.shape
        is_pure = len(np.unique(y)) == 1

        if depth >= self.max_depth or is_pure or n_samples < self.min_samples_split:
            return Node(value=self._leaf_value(y))

        feat_idxs = self._get_features(n_features)
        best_feat, best_thresh, best_gain = self._best_split(X, y, feat_idxs)

        if best_feat is None or best_thresh is None or best_gain < self.min_impurity_decrease:
            return Node(value=self._leaf_value(y))

        left_idx = X[:, best_feat] <= best_thresh
        right_idx = ~left_idx

        if not np.any(left_idx) or not np.any(right_idx):
            return Node(value=self._leaf_value(y))

        self.feature_importances_[best_feat] += best_gain * n_samples  # type: ignore[index]

        left_node = self._build_tree(X[left_idx], y[left_idx], depth + 1)
        right_node = self._build_tree(X[right_idx], y[right_idx], depth + 1)
        return Node(feature=best_feat, threshold=best_thresh, left=left_node, right=right_node)

    def _get_features(self, n_features: int) -> np.ndarray:
        if self.max_features is None:
            return np.arange(n_features)

        if isinstance(self.max_features, str):
            if self.max_features == "sqrt":
                n_select = int(np.sqrt(n_features))
            elif self.max_features == "log2":
                n_select = int(np.log2(n_features))
            else:
                n_select = n_features
        elif isinstance(self.max_features, float):
            n_select = int(self.max_features * n_features)
        else:
            n_select = int(self.max_features)

        n_select = max(1, min(n_features, n_select))
        return self._rng.choice(n_features, n_select, replace=False)

    def _impurity_from_probs(self, probs: np.ndarray) -> np.ndarray:
        if self.criterion == "entropy":
            safe = np.where(probs > 0, probs, 1.0)
            return -np.sum(np.where(probs > 0, probs * np.log2(safe), 0.0), axis=-1)
        return 1.0 - np.sum(probs ** 2, axis=-1)

    def _best_split(
        self, X: np.ndarray, y: np.ndarray, feat_idxs: np.ndarray
    ) -> Tuple[Optional[int], Optional[float], float]:
        n = len(y)
        best_gain = -1.0
        best_feat: Optional[int] = None
        best_thresh: Optional[float] = None

        if self.task == "classify":
            n_classes = len(self.classes)  # type: ignore[arg-type]
            total_counts = np.bincount(y, minlength=n_classes).astype(float)
            parent_imp = float(self._impurity_from_probs(total_counts / n))
            eye = np.eye(n_classes, dtype=float)
        else:
            total_sum = float(np.sum(y))
            total_sq = float(np.sum(y ** 2))
            parent_imp = float(max(0.0, total_sq / n - (total_sum / n) ** 2))

        for feat in feat_idxs:
            col = X[:, feat]
            order = np.argsort(col, kind="mergesort")
            x_sorted = col[order]
            valid = x_sorted[:-1] != x_sorted[1:]
            if not np.any(valid):
                continue

            y_sorted = y[order]
            n_l = np.arange(1, n, dtype=float)[valid]
            n_r = n - n_l

            if self.task == "classify":
                cum_counts = np.cumsum(eye[y_sorted], axis=0)[:-1][valid]
                right_counts = total_counts - cum_counts
                imp_l = self._impurity_from_probs(cum_counts / n_l[:, None])
                imp_r = self._impurity_from_probs(right_counts / n_r[:, None])
            else:
                cum_sum = np.cumsum(y_sorted)[:-1][valid]
                cum_sq = np.cumsum(y_sorted ** 2)[:-1][valid]
                rem_sum = total_sum - cum_sum
                rem_sq = total_sq - cum_sq
                imp_l = np.maximum(0.0, cum_sq / n_l - (cum_sum / n_l) ** 2)
                imp_r = np.maximum(0.0, rem_sq / n_r - (rem_sum / n_r) ** 2)

            gains = parent_imp - (n_l / n) * imp_l - (n_r / n) * imp_r
            best_pos = int(np.argmax(gains))
            gain = float(gains[best_pos])
            if gain > best_gain:
                split_idx = int(np.flatnonzero(valid)[best_pos])
                best_gain = gain
                best_feat = int(feat)
                best_thresh = float(0.5 * (x_sorted[split_idx] + x_sorted[split_idx + 1]))

        return best_feat, best_thresh, best_gain

    def _leaf_value(self, y: np.ndarray) -> Any:
        if self.task == "classify":
            n_classes = len(self.classes)  # type: ignore[arg-type]
            counts = np.bincount(y, minlength=n_classes)
            probs = counts / len(y)
            majority_class = self.classes[int(np.argmax(counts))]  # type: ignore[index]
            return {"class": majority_class, "probs": probs}
        return float(np.mean(y))

    def predict(self, X: Union[pd.DataFrame, pd.Series, np.ndarray]) -> np.ndarray:
        """Predict labels/values for samples."""
        if isinstance(X, (pd.DataFrame, pd.Series)):
            X_arr = np.asarray(X.values, dtype=float)
        else:
            X_arr = np.asarray(X, dtype=float)

        leaf_vals = [self._traverse_tree(x, self.root) for x in X_arr]
        if self.task == "classify":
            return np.array([v["class"] for v in leaf_vals])
        return np.array(leaf_vals, dtype=float)

    def predict_proba(self, X: Union[pd.DataFrame, pd.Series, np.ndarray]) -> np.ndarray:
        """Predict class probabilities."""
        if self.task != "classify":
            raise ValueError("predict_proba is only available for classification.")

        if isinstance(X, (pd.DataFrame, pd.Series)):
            X_arr = np.asarray(X.values, dtype=float)
        else:
            X_arr = np.asarray(X, dtype=float)

        leaf_vals = [self._traverse_tree(x, self.root) for x in X_arr]
        return np.array([v["probs"] for v in leaf_vals], dtype=float)

    def _traverse_tree(self, x: np.ndarray, node: Optional[Node]) -> Any:
        while node is not None and not node.is_leaf():
            if x[node.feature] <= node.threshold:  # type: ignore[index, operator]
                node = node.left
            else:
                node = node.right
        return node.value  # type: ignore[union-attr]

    def score(self, X: Any, y: Any) -> float:
        """Return accuracy for classification or R^2 for regression."""
        preds = self.predict(X)
        return accuracy(y, preds) if self.task == "classify" else r2(y, preds)
