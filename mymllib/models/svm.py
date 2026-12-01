from typing import Any, List, Optional, Union

import numpy as np
import pandas as pd

from ..base import BaseEstimator, ClassifierMixin


def _linear_kernel(x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
    return x1 @ x2.T


def _rbf_kernel(x1: np.ndarray, x2: np.ndarray, gamma: float) -> np.ndarray:
    sq1 = np.sum(x1 ** 2, axis=1, keepdims=True)
    sq2 = np.sum(x2 ** 2, axis=1, keepdims=True)
    return np.exp(-gamma * np.maximum(sq1 + sq2.T - 2 * (x1 @ x2.T), 0.0))


def _poly_kernel(x1: np.ndarray, x2: np.ndarray, degree: int) -> np.ndarray:
    return (1.0 + x1 @ x2.T) ** degree


class SVM(BaseEstimator, ClassifierMixin):
    """Support Vector Machine using cached SMO (binary + One-vs-Rest multiclass)."""

    def __init__(
        self,
        C: float = 1.0,
        kernel: str = "linear",
        gamma: Optional[float] = None,
        degree: int = 3,
        tol: float = 1e-3,
        max_iter: int = 1000,
        seed: Optional[int] = None,
    ) -> None:
        self.C = C
        self.kernel = kernel
        self.gamma = gamma
        self.degree = degree
        self.tol = tol
        self.max_iter = max_iter
        self.seed = seed

        self.alpha: Any = None
        self.b: float = 0.0
        self.support_vectors_: Any = None
        self.support_vector_labels_: Any = None
        self.support_vector_alphas_: Any = None
        self.classes_: Any = None
        self._ovr_models: List["SVM"] = []

    def _get_kernel_matrix(self, X1: np.ndarray, X2: np.ndarray) -> np.ndarray:
        if self.kernel == "linear":
            return _linear_kernel(X1, X2)
        if self.kernel == "rbf":
            gamma = self.gamma if self.gamma is not None else 1.0 / X1.shape[1]
            return _rbf_kernel(X1, X2, gamma)
        if self.kernel == "poly":
            return _poly_kernel(X1, X2, self.degree)
        raise ValueError(f"Unknown kernel: {self.kernel}")

    def _fit_binary(self, X: np.ndarray, y_mapped: np.ndarray, K: np.ndarray) -> None:
        n_samples = X.shape[0]
        self.alpha = np.zeros(n_samples, dtype=float)
        self.b = 0.0
        rng = np.random.default_rng(self.seed)

        # Cache E = f(X) - y_mapped and update incrementally on every step (O(N) vs O(N^2))
        E = -y_mapped.astype(float).copy()
        passes = 0

        while passes < self.max_iter:
            num_changed = 0
            for i in range(n_samples):
                E_i = float(E[i])
                r_i = E_i * y_mapped[i]
                if not ((r_i < -self.tol and self.alpha[i] < self.C) or (r_i > self.tol and self.alpha[i] > 0)):
                    continue

                # Pick j maximizing |E_i - E_j| among non-i indices, falling back to RNG if tied
                diffs = np.abs(E_i - E)
                diffs[i] = -1.0
                j = int(np.argmax(diffs))
                if diffs[j] <= 0:
                    j = int(rng.integers(0, n_samples - 1))
                    if j >= i:
                        j += 1

                E_j = float(E[j])
                alpha_i_old = float(self.alpha[i])
                alpha_j_old = float(self.alpha[j])

                if y_mapped[i] != y_mapped[j]:
                    L = max(0.0, alpha_j_old - alpha_i_old)
                    H = min(self.C, self.C + alpha_j_old - alpha_i_old)
                else:
                    L = max(0.0, alpha_i_old + alpha_j_old - self.C)
                    H = min(self.C, alpha_i_old + alpha_j_old)
                if L == H:
                    continue

                eta = 2.0 * K[i, j] - K[i, i] - K[j, j]
                if eta >= 0:
                    continue

                alpha_j_new = float(np.clip(alpha_j_old - (y_mapped[j] * (E_i - E_j)) / eta, L, H))
                if abs(alpha_j_new - alpha_j_old) < self.tol:
                    continue

                alpha_i_new = alpha_i_old + y_mapped[i] * y_mapped[j] * (alpha_j_old - alpha_j_new)

                b_old = self.b
                b1 = b_old - E_i - y_mapped[i] * (alpha_i_new - alpha_i_old) * K[i, i] - y_mapped[j] * (alpha_j_new - alpha_j_old) * K[i, j]
                b2 = b_old - E_j - y_mapped[i] * (alpha_i_new - alpha_i_old) * K[i, j] - y_mapped[j] * (alpha_j_new - alpha_j_old) * K[j, j]

                if 0.0 < alpha_i_new < self.C:
                    self.b = float(b1)
                elif 0.0 < alpha_j_new < self.C:
                    self.b = float(b2)
                else:
                    self.b = float(0.5 * (b1 + b2))

                d_i = y_mapped[i] * (alpha_i_new - alpha_i_old)
                d_j = y_mapped[j] * (alpha_j_new - alpha_j_old)
                E += d_i * K[:, i] + d_j * K[:, j] + (self.b - b_old)

                self.alpha[i] = alpha_i_new
                self.alpha[j] = alpha_j_new
                num_changed += 1

            passes = 0 if num_changed > 0 else passes + 1

        sv_indices = self.alpha > self.tol
        self.support_vectors_ = X[sv_indices]
        self.support_vector_labels_ = y_mapped[sv_indices]
        self.support_vector_alphas_ = self.alpha[sv_indices]

    def fit(self, X: Union[np.ndarray, pd.DataFrame], y: Union[np.ndarray, pd.DataFrame, pd.Series]) -> "SVM":
        """Fit SVM (binary SMO or One-vs-Rest multiclass)."""
        X_arr = np.asarray(X.values if hasattr(X, "values") else X, dtype=float)
        y_arr = np.asarray(y.values if hasattr(y, "values") else y).ravel()

        self.classes_ = np.unique(y_arr)
        self._ovr_models = []
        n_classes = len(self.classes_)

        if n_classes < 2:
            self.support_vectors_ = X_arr[:0]
            self.support_vector_labels_ = np.array([])
            self.support_vector_alphas_ = np.array([])
            return self

        K = self._get_kernel_matrix(X_arr, X_arr)
        if n_classes == 2:
            y_mapped = np.where(y_arr == self.classes_[1], 1, -1)
            self._fit_binary(X_arr, y_mapped, K)
        else:
            for idx, cls in enumerate(self.classes_):
                sub = SVM(
                    C=self.C,
                    kernel=self.kernel,
                    gamma=self.gamma,
                    degree=self.degree,
                    tol=self.tol,
                    max_iter=self.max_iter,
                    seed=None if self.seed is None else self.seed + idx,
                )
                sub.classes_ = np.array([0, 1])
                y_mapped = np.where(y_arr == cls, 1, -1)
                sub._fit_binary(X_arr, y_mapped, K)
                self._ovr_models.append(sub)
        return self

    def decision_function(self, X: Union[np.ndarray, pd.DataFrame]) -> Union[np.ndarray, pd.Series]:
        """Return raw decision values (shape (n,) for binary, (n, K) for multiclass)."""
        is_pandas = isinstance(X, pd.DataFrame)
        index = X.index if isinstance(X, pd.DataFrame) else None
        X_arr = np.asarray(X.values if isinstance(X, pd.DataFrame) else X, dtype=float)

        if self.classes_ is None:
            raise ValueError("The model is not fitted yet.")

        if self._ovr_models:
            scores = np.column_stack([m.decision_function(X_arr) for m in self._ovr_models])
            return scores

        if len(self.classes_) == 1:
            dec = np.ones(len(X_arr), dtype=float)
        elif len(self.support_vectors_) == 0:
            dec = np.full(len(X_arr), self.b, dtype=float)
        else:
            K = self._get_kernel_matrix(self.support_vectors_, X_arr)
            dec = np.sum((self.support_vector_alphas_ * self.support_vector_labels_)[:, np.newaxis] * K, axis=0) + self.b

        if is_pandas:
            return pd.Series(dec, index=index)
        return dec

    def predict(self, X: Union[np.ndarray, pd.DataFrame]) -> Union[np.ndarray, pd.Series]:
        """Predict class labels for samples in X."""
        is_pandas = isinstance(X, pd.DataFrame)
        index = X.index if isinstance(X, pd.DataFrame) else None
        decision = self.decision_function(X)
        decision_vals = np.asarray(decision.values if isinstance(decision, pd.Series) else decision)

        if len(self.classes_) == 1:
            y_pred = np.full(len(decision_vals), self.classes_[0])
        elif self._ovr_models:
            y_pred = self.classes_[np.argmax(decision_vals, axis=1)]
        else:
            y_pred_mapped = np.sign(decision_vals)
            y_pred_mapped[y_pred_mapped == 0] = 1
            y_pred = np.where(y_pred_mapped == 1, self.classes_[1], self.classes_[0])

        if is_pandas:
            return pd.Series(y_pred, index=index)
        return y_pred

    def support_vectors(self) -> Optional[np.ndarray]:
        """Return the support vectors (binary SVM)."""
        return self.support_vectors_
