import inspect
from typing import Any, Dict, List


class BaseEstimator:
    """Lightweight base class providing parameter introspection, validation, and clean repr."""

    @classmethod
    def _get_param_names(cls) -> List[str]:
        """Extract constructor parameter names via signature introspection."""
        init = cls.__init__
        if init is object.__init__:
            return []
        sig = inspect.signature(init)
        return sorted(
            p.name
            for p in sig.parameters.values()
            if p.name != "self" and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)
        )

    def get_params(self, deep: bool = True) -> Dict[str, Any]:
        """Return estimator parameters as a dict (supports nested estimators if deep=True)."""
        out: Dict[str, Any] = {}
        for key in self._get_param_names():
            value = getattr(self, key)
            out[key] = value
            if deep and hasattr(value, "get_params") and not isinstance(value, type):
                for sub_key, sub_val in value.get_params(deep=True).items():
                    out[f"{key}__{sub_key}"] = sub_val
        return out

    def set_params(self, **params: Any) -> Any:
        """Set and validate estimator parameters (supports 'step__param' routing)."""
        if not params:
            return self
        valid_params = self.get_params(deep=True)
        nested: Dict[str, Dict[str, Any]] = {}

        for key, value in params.items():
            if "__" in key:
                head, sub_key = key.split("__", 1)
                if head not in valid_params:
                    raise ValueError(
                        f"Invalid parameter {key!r} for {type(self).__name__}. "
                        f"Valid parameters: {sorted(self._get_param_names())}."
                    )
                nested.setdefault(head, {})[sub_key] = value
            else:
                if key not in self._get_param_names():
                    raise ValueError(
                        f"Invalid parameter {key!r} for {type(self).__name__}. "
                        f"Valid parameters: {sorted(self._get_param_names())}."
                    )
                setattr(self, key, value)

        for head, sub_params in nested.items():
            getattr(self, head).set_params(**sub_params)

        return self

    def __repr__(self) -> str:
        params = [f"{k}={getattr(self, k)!r}" for k in self._get_param_names()]
        return f"{type(self).__name__}({', '.join(params)})"


class ClassifierMixin:
    """Mixin adding default accuracy .score() for classifiers."""

    def score(self, X: Any, y: Any) -> float:
        """Return mean accuracy on (X, y)."""
        from .metrics.scores import accuracy

        return accuracy(y, self.predict(X))  # type: ignore[attr-defined]


class RegressorMixin:
    """Mixin adding default R^2 .score() for regressors."""

    def score(self, X: Any, y: Any) -> float:
        """Return R^2 score on (X, y)."""
        from .metrics.scores import r2

        return r2(y, self.predict(X))  # type: ignore[attr-defined]


class TransformerMixin:
    """Mixin adding default .fit_transform() when fit & transform are implemented."""

    def fit_transform(self, X: Any, y: Any = None) -> Any:
        """Fit to data and transform it."""
        sig = inspect.signature(self.fit)  # type: ignore[attr-defined]
        if len(sig.parameters) >= 2:
            return self.fit(X, y).transform(X)  # type: ignore[attr-defined]
        return self.fit(X).transform(X)  # type: ignore[attr-defined]
