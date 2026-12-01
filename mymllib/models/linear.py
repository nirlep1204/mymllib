import numpy as np
from typing import Union, Optional, Any

from ..base import BaseEstimator, RegressorMixin
from ..nn.optimizers import resolve_optimizer


class Linear(BaseEstimator, RegressorMixin):
    def __init__(self, method: str = "gd", lr: float = 0.01, max_iter: int = 1000, batch_size: Optional[int] = None, reg: Optional[str] = None, alpha: float = 0.0, optimizer: Union[str, Any, None] = None, seed: Optional[int] = None) -> None:
        """Initialize Linear Regression.
        
        Parameters:
        - method: 'gd' (gradient descent) or 'normal'/'closed' (normal equation)
        - lr: learning rate for gradient descent
        - max_iter: number of iterations/epochs
        - batch_size: None for Batch GD, 1 for Stochastic GD (SGD), or int (e.g. 32) for Mini-Batch GD
        - reg: 'l1', 'l2', or None
        - alpha: regularization strength
        - optimizer: None/'gd', 'momentum', 'nag', 'adagrad', 'adadelta', 'rmsprop', 'adam', 'adamw', 'adamax', 'nadam', or optimizer instance
        - seed: random seed for shuffling in SGD / Mini-Batch GD
        """
        self.method = str(method).strip("'\" \t\r\n").lower() if method is not None else "gd"
        self.lr = float(lr)
        self.max_iter = int(max_iter)
        self.batch_size = int(batch_size) if batch_size is not None else None
        self.reg = str(reg).strip("'\" \t\r\n").lower() if reg is not None else None
        self.alpha = float(alpha)
        self.optimizer = optimizer
        self.seed = int(seed) if seed is not None else None
        self.weights = None
        self.losses = [] # type: ignore

    @property
    def w(self) -> Optional[np.ndarray]:
        """Feature weights / coefficients (excluding intercept)."""
        if self.weights is None:
            return None
        return self.weights[1:]

    @property
    def b(self) -> Optional[float]:
        """Bias / intercept term."""
        if self.weights is None:
            return None
        return float(self.weights[0])

    def fit(self, X: Union[np.ndarray, Any], y: Union[np.ndarray, Any]) -> "Linear":
        """Fit the model to the data."""
        X = np.asarray(X)
        y = np.asarray(y)

        if X.ndim == 1:
            X = X.reshape(-1, 1)
        if y.ndim > 1:
            y = y.squeeze()

        if X.shape[0] != y.shape[0]:
            raise ValueError("X and y must have the same number of rows.")

        m, n = X.shape
        X_b = np.c_[np.ones((m, 1)), X]

        if self.method in ("normal", "closed", "exact"):
            if self.reg == "l1":
                raise ValueError("L1 regularization has no closed-form normal equation; use method='gd'.")
            if self.reg == "l2":
                eye = np.eye(n + 1)
                eye[0, 0] = 0
                self.weights = np.linalg.pinv(X_b.T @ X_b + self.alpha * eye) @ X_b.T @ y
            else:
                self.weights = np.linalg.pinv(X_b.T @ X_b) @ X_b.T @ y
            
            # Compute final single-step cost for reference
            full_preds = X_b @ self.weights
            final_cost = (1 / (2 * m)) * np.sum((full_preds - y) ** 2)
            self.losses = [final_cost]
        elif self.method in ("gd", "gradient_descent"):
            self.weights = np.zeros(n + 1) # type: ignore
            
            # Record initial baseline loss before gradient steps
            init_preds = X_b @ self.weights
            init_cost = (1 / (2 * m)) * np.sum((init_preds - y) ** 2)
            self.losses = [init_cost]
            
            rng = np.random.default_rng(self.seed)
            b_size = m if (self.batch_size is None or self.batch_size >= m) else max(1, int(self.batch_size))
            opt = resolve_optimizer(self.optimizer, lr=self.lr)
            
            for _ in range(self.max_iter):
                if b_size < m:
                    indices = rng.permutation(m)
                    X_b_shuffled = X_b[indices]
                    y_shuffled = y[indices]
                else:
                    X_b_shuffled = X_b
                    y_shuffled = y

                for start in range(0, m, b_size):
                    end = min(start + b_size, m)
                    X_batch = X_b_shuffled[start:end]
                    y_batch = y_shuffled[start:end]
                    k = end - start
                    
                    preds = X_batch @ self.weights
                    error = preds - y_batch
                    grad = (1 / k) * (X_batch.T @ error)
                    
                    if self.reg == "l2":
                        reg_grad = (self.alpha / k) * self.weights
                        reg_grad[0] = 0
                        grad += reg_grad
                    elif self.reg == "l1":
                        reg_grad = (self.alpha / k) * np.sign(self.weights) # type: ignore
                        reg_grad[0] = 0
                        grad += reg_grad
                    
                    opt.step_array(self.weights, grad)
                
                full_preds = X_b @ self.weights
                cost = (1 / (2 * m)) * np.sum((full_preds - y) ** 2)
                self.losses.append(cost)
        else:
            raise ValueError("Method must be 'gd' or 'normal'.")

        return self

    def predict(self, X: Union[np.ndarray, Any]) -> np.ndarray:
        """Predict target values."""
        if self.weights is None:
            raise ValueError("Model has not been fitted yet. Call .fit() first.")
        X = np.asarray(X)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        X_b = np.c_[np.ones((X.shape[0], 1)), X]
        return X_b @ self.weights

    def cost(self, X: Union[np.ndarray, Any], y: Union[np.ndarray, Any]) -> float:
        """Calculate MSE cost."""
        X = np.asarray(X)
        y = np.asarray(y)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        if y.ndim > 1:
            y = y.squeeze()
        
        preds = self.predict(X)
        m = len(y)
        return (1 / (2 * m)) * np.sum((preds - y) ** 2)


class ElasticNet(BaseEstimator, RegressorMixin):
    """Linear Regression with combined L1 (Lasso) and L2 (Ridge) regularization."""

    def __init__(
        self,
        lr: float = 0.01,
        max_iter: int = 1000,
        alpha: float = 1.0,
        l1_ratio: float = 0.5,
        batch_size: Optional[int] = None,
        optimizer: Union[str, Any, None] = None,
        seed: Optional[int] = None,
    ) -> None:
        if not 0.0 <= l1_ratio <= 1.0:
            raise ValueError(f"l1_ratio must be in [0, 1], got {l1_ratio}.")
        self.lr = float(lr)
        self.max_iter = int(max_iter)
        self.alpha = float(alpha)
        self.l1_ratio = float(l1_ratio)
        self.batch_size = int(batch_size) if batch_size is not None else None
        self.optimizer = optimizer
        self.seed = int(seed) if seed is not None else None
        self.weights: Optional[np.ndarray] = None
        self.losses: list = []

    @property
    def w(self) -> Optional[np.ndarray]:
        return None if self.weights is None else self.weights[1:]

    @property
    def b(self) -> Optional[float]:
        return None if self.weights is None else float(self.weights[0])

    def fit(self, X: Union[np.ndarray, Any], y: Union[np.ndarray, Any]) -> "ElasticNet":
        """Fit ElasticNet regression using mini-batch or batch gradient descent."""
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=float)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(-1, 1)
        if y_arr.ndim > 1:
            y_arr = y_arr.squeeze()
        if X_arr.shape[0] != y_arr.shape[0]:
            raise ValueError("X and y must have the same number of rows.")

        m, n = X_arr.shape
        X_b = np.c_[np.ones((m, 1)), X_arr]
        self.weights = np.zeros(n + 1)
        self.losses = [float((1 / (2 * m)) * np.sum((X_b @ self.weights - y_arr) ** 2))]

        rng = np.random.default_rng(self.seed)
        b_size = m if (self.batch_size is None or self.batch_size >= m) else max(1, self.batch_size)
        opt = resolve_optimizer(self.optimizer, lr=self.lr)

        for _ in range(self.max_iter):
            if b_size < m:
                indices = rng.permutation(m)
                X_cur, y_cur = X_b[indices], y_arr[indices]
            else:
                X_cur, y_cur = X_b, y_arr

            for start in range(0, m, b_size):
                end = min(start + b_size, m)
                X_batch, y_batch = X_cur[start:end], y_cur[start:end]
                k = end - start
                grad = (1 / k) * (X_batch.T @ (X_batch @ self.weights - y_batch))
                l1_grad = self.alpha * self.l1_ratio * np.sign(self.weights)
                l2_grad = self.alpha * (1.0 - self.l1_ratio) * self.weights
                reg_grad = (l1_grad + l2_grad) / k
                reg_grad[0] = 0.0
                opt.step_array(self.weights, grad + reg_grad)

            self.losses.append(float((1 / (2 * m)) * np.sum((X_b @ self.weights - y_arr) ** 2)))
        return self

    def predict(self, X: Union[np.ndarray, Any]) -> np.ndarray:
        """Predict target values."""
        if self.weights is None:
            raise ValueError("Model has not been fitted yet. Call .fit() first.")
        X_arr = np.asarray(X, dtype=float)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(-1, 1)
        return np.c_[np.ones((X_arr.shape[0], 1)), X_arr] @ self.weights

