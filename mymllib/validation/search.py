import copy
import itertools
from typing import Any, Callable, Dict, Iterator, List, Optional

import numpy as np

from ..base import BaseEstimator
from .cv import cross_validate


def _apply_params(estimator: Any, params: Dict[str, Any]) -> None:
    """Apply hyperparameters using set_params when available, validating unknown names."""
    if hasattr(estimator, "set_params"):
        estimator.set_params(**params)
        return
    for k, v in params.items():
        if not hasattr(estimator, k):
            raise ValueError(f"Invalid parameter {k!r} for {type(estimator).__name__}.")
        setattr(estimator, k, v)


class _BaseSearchCV(BaseEstimator):
    """Shared cross-validated hyperparameter search runner."""

    _search_title = "SearchCV Results"

    def __init__(
        self,
        model: Any,
        cv: Any = 5,
        metric: Optional[Callable] = None,
        seed: Optional[int] = None,
    ) -> None:
        self.model = model
        self.cv = cv
        self.metric = metric
        self.seed = seed

        self.best_params_: Optional[Dict[str, Any]] = None
        self.best_score_ = -np.inf
        self.best_model_: Optional[Any] = None
        self.cv_results_: List[Dict[str, Any]] = []

    def _candidates(self) -> List[Dict[str, Any]]:
        raise NotImplementedError

    def fit(self, X: Any, y: Any) -> Any:
        """Fit all candidate parameter sets and refit the best model on full data."""
        candidates = self._candidates()
        if not candidates:
            raise ValueError("Parameter search space produced 0 candidates.")

        self.cv_results_ = []
        best_score = -np.inf
        best_params: Optional[Dict[str, Any]] = None

        for params in candidates:
            candidate_model = copy.deepcopy(self.model)
            _apply_params(candidate_model, params)

            scores = cross_validate(candidate_model, X, y, cv=self.cv, metric=self.metric, seed=self.seed)
            mean_score = float(np.mean(scores))
            std_score = float(np.std(scores))

            self.cv_results_.append({
                "params": params,
                "mean_score": mean_score,
                "std_score": std_score,
                "scores": scores.tolist(),
            })

            if mean_score > best_score:
                best_score = mean_score
                best_params = params

        self.best_score_ = best_score
        self.best_params_ = best_params

        self.best_model_ = copy.deepcopy(self.model)
        if self.best_params_ is not None:
            _apply_params(self.best_model_, self.best_params_)
        if hasattr(self.best_model_, "fit"):
            self.best_model_.fit(X, y)

        return self

    def predict(self, X: Any) -> Any:
        """Predict using the best fitted model."""
        if self.best_model_ is None:
            raise ValueError(f"This {type(self).__name__} instance is not fitted yet. Call .fit() first.")
        return self.best_model_.predict(X)

    def predict_proba(self, X: Any) -> Any:
        """Predict probabilities using the best fitted model."""
        if self.best_model_ is None:
            raise ValueError(f"This {type(self).__name__} instance is not fitted yet. Call .fit() first.")
        if hasattr(self.best_model_, "predict_proba"):
            return self.best_model_.predict_proba(X)
        raise AttributeError(f"{type(self.best_model_).__name__} does not support predict_proba.")

    def score(self, X: Any, y: Any) -> float:
        """Score using the best fitted model."""
        if self.best_model_ is None:
            raise ValueError(f"This {type(self).__name__} instance is not fitted yet. Call .fit() first.")
        if hasattr(self.best_model_, "score"):
            return float(self.best_model_.score(X, y))
        if self.metric is not None:
            return float(self.metric(y, self.best_model_.predict(X)))
        raise AttributeError(f"{type(self.best_model_).__name__} does not support score().")

    def summary(self) -> None:
        """Print a ranked summary table of hyperparameter search results."""
        sorted_results = sorted(self.cv_results_, key=lambda r: r["mean_score"], reverse=True)
        print("=" * 65)
        print(self._search_title.center(65))
        print("=" * 65)
        print(f"Best Score : {self.best_score_:.4f}")
        print(f"Best Params: {self.best_params_}")
        print("-" * 65)
        print(f"{'Rank':<5} | {'Mean Score':<12} | {'Std Dev':<10} | {'Parameters'}")
        print("-" * 65)
        for rank, res in enumerate(sorted_results, start=1):
            p_str = ", ".join(f"{k}={v}" for k, v in res["params"].items())
            print(f"{rank:<5} | {res['mean_score']:<12.4f} | {res['std_score']:<10.4f} | {p_str}")
        print("=" * 65)


class GridSearchCV(_BaseSearchCV):
    """Exhaustive hyperparameter grid search using cross-validation."""

    _search_title = "GridSearchCV Results"

    def __init__(
        self,
        model: Any,
        param_grid: Dict[str, List[Any]],
        cv: Any = 5,
        metric: Optional[Callable] = None,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__(model=model, cv=cv, metric=metric, seed=seed)
        self.param_grid = param_grid

    def _generate_candidates(self) -> Iterator[Dict[str, Any]]:
        keys = list(self.param_grid.keys())
        values = list(self.param_grid.values())
        for combination in itertools.product(*values):
            yield dict(zip(keys, combination))

    def _candidates(self) -> List[Dict[str, Any]]:
        return list(self._generate_candidates())


class RandomSearchCV(_BaseSearchCV):
    """Randomized hyperparameter search using cross-validation."""

    _search_title = "RandomSearchCV Results"

    def __init__(
        self,
        model: Any,
        param_distributions: Dict[str, List[Any]],
        n_iter: int = 10,
        cv: Any = 5,
        metric: Optional[Callable] = None,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__(model=model, cv=cv, metric=metric, seed=seed)
        self.param_distributions = param_distributions
        self.n_iter = int(n_iter)

    def _sample_candidates(self) -> List[Dict[str, Any]]:
        rng = np.random.default_rng(self.seed)
        keys = list(self.param_distributions.keys())
        sampled: List[Dict[str, Any]] = []
        seen = set()

        max_possible = 1
        for v in self.param_distributions.values():
            max_possible *= len(v)

        target_iter = min(self.n_iter, max_possible)

        while len(sampled) < target_iter:
            combo = {}
            for k in keys:
                options = self.param_distributions[k]
                combo[k] = options[int(rng.integers(0, len(options)))]

            combo_tuple = tuple(sorted((k, repr(v)) for k, v in combo.items()))
            if combo_tuple not in seen:
                seen.add(combo_tuple)
                sampled.append(combo)

        return sampled

    def _candidates(self) -> List[Dict[str, Any]]:
        return self._sample_candidates()
