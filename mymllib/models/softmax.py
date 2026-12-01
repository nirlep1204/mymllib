import numpy as np
from typing import Union, Optional, Any

from ..base import BaseEstimator, ClassifierMixin
from ..nn.optimizers import resolve_optimizer

def _softmax(z):
    """Compute softmax values for each sets of scores in z."""
    exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)

class Softmax(BaseEstimator, ClassifierMixin):
    def __init__(self, lr: float = 0.01, max_iter: int = 1000, batch_size: Optional[int] = None, optimizer: Union[str, Any, None] = None, seed: Optional[int] = None) -> None:
        """Initialize the Softmax model.
        
        Parameters:
        - lr: learning rate
        - max_iter: number of iterations/epochs
        - batch_size: None for Batch GD, 1 for Stochastic GD (SGD), or int (e.g. 32) for Mini-Batch GD
        - optimizer: None/'gd', 'momentum', 'nag', 'adagrad', 'adadelta', 'rmsprop', 'adam', 'adamw', 'adamax', 'nadam', or optimizer instance
        - seed: random seed for shuffling in SGD / Mini-Batch GD
        """
        self.lr = lr
        self.max_iter = max_iter
        self.batch_size = batch_size
        self.optimizer = optimizer
        self.seed = seed
        self.weights = None
        self.classes = None
        self.losses = [] # type: ignore

    def fit(self, X: Union[np.ndarray, Any], y: Union[np.ndarray, Any]) -> "Softmax":
        """Fit the model to the training data."""
        if hasattr(X, 'values'):
            X = X.values
        if hasattr(y, 'values'):
            y = y.values
            
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)

        if X.shape[0] != y.shape[0]:
            raise ValueError("X and y must have the same number of rows.")

        m, n = X.shape
        X_b = np.c_[np.ones((m, 1)), X]
        
        self.classes = np.unique(y) # type: ignore
        k = len(self.classes) # type: ignore
        
        # one-hot encode y
        Y = np.zeros((m, k))
        for i, c in enumerate(self.classes): # type: ignore
            Y[:, i] = (y == c).astype(float)
            
        self.weights = np.zeros((n + 1, k)) # type: ignore
        self.losses = []
        rng = np.random.default_rng(self.seed)

        b_size = m if (self.batch_size is None or self.batch_size >= m) else max(1, int(self.batch_size))
        opt = resolve_optimizer(self.optimizer, lr=self.lr)

        for _ in range(self.max_iter):
            if b_size < m:
                indices = rng.permutation(m)
                X_b_shuffled = X_b[indices]
                Y_shuffled = Y[indices]
            else:
                X_b_shuffled = X_b
                Y_shuffled = Y

            for start in range(0, m, b_size):
                end = min(start + b_size, m)
                X_batch = X_b_shuffled[start:end]
                Y_batch = Y_shuffled[start:end]
                batch_k = end - start

                logits = X_batch @ self.weights
                probs = _softmax(logits)
                
                grad = (1 / batch_k) * X_batch.T @ (probs - Y_batch)
                opt.step_array(self.weights, grad)
            
            # Record full-epoch loss
            full_logits = X_b @ self.weights
            full_probs = _softmax(full_logits)
            probs_clipped = np.clip(full_probs, 1e-15, 1.0)
            loss = -(1 / m) * np.sum(Y * np.log(probs_clipped))
            self.losses.append(loss)
            
        return self

    def predict_proba(self, X: Union[np.ndarray, Any]) -> np.ndarray:
        """Return probability estimates for each class."""
        if hasattr(X, 'values'):
            X = X.values
            
        X = np.asarray(X, dtype=float)
        m = X.shape[0]
        X_b = np.c_[np.ones((m, 1)), X]
        
        logits = X_b @ self.weights
        return _softmax(logits)

    def predict(self, X: Union[np.ndarray, Any]) -> np.ndarray:
        """Predict class labels for samples in X."""
        probs = self.predict_proba(X)
        class_indices = np.argmax(probs, axis=1)
        return self.classes[class_indices] # type: ignore
