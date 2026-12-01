import inspect
from typing import Any, Dict, List, Optional, Tuple, Union

from .base import BaseEstimator


class Pipeline(BaseEstimator):
    """Chain preprocessing transformers and a final estimator cleanly (prevents CV data leakage)."""

    def __init__(self, steps: List[Tuple[str, Any]]) -> None:
        if not steps:
            raise ValueError("Pipeline requires at least one (name, step) tuple.")
        names = [name for name, _ in steps]
        if len(set(names)) != len(names):
            raise ValueError(f"Step names must be unique, got {names}.")
        self.steps = list(steps)

    @property
    def named_steps(self) -> Dict[str, Any]:
        """Dictionary mapping step names to step objects."""
        return dict(self.steps)

    def __getitem__(self, ind: Union[int, str]) -> Any:
        if isinstance(ind, int):
            return self.steps[ind][1]
        if isinstance(ind, str):
            return self.named_steps[ind]
        raise TypeError(f"Indexing expects int or str, got {type(ind).__name__}.")

    def get_params(self, deep: bool = True) -> Dict[str, Any]:
        """Return parameters including named steps and nested 'step__param' entries."""
        out: Dict[str, Any] = {"steps": self.steps}
        if not deep:
            return out
        for name, step in self.steps:
            out[name] = step
            if hasattr(step, "get_params"):
                for sub_key, sub_val in step.get_params(deep=True).items():
                    out[f"{name}__{sub_key}"] = sub_val
        return out

    def set_params(self, **params: Any) -> "Pipeline":
        """Set pipeline step objects or nested step parameters using 'step__param'."""
        if not params:
            return self
        if "steps" in params:
            self.steps = list(params.pop("steps"))

        step_dict = dict(self.steps)
        nested: Dict[str, Dict[str, Any]] = {}
        for key, value in params.items():
            if "__" in key:
                step_name, sub_key = key.split("__", 1)
                if step_name not in step_dict:
                    raise ValueError(f"Unknown pipeline step {step_name!r} in parameter {key!r}.")
                nested.setdefault(step_name, {})[sub_key] = value
            elif key in step_dict:
                step_dict[key] = value
            else:
                raise ValueError(f"Invalid parameter {key!r} for Pipeline.")

        self.steps = [(name, step_dict[name]) for name, _ in self.steps]
        for step_name, sub_params in nested.items():
            step = step_dict[step_name]
            if hasattr(step, "set_params"):
                step.set_params(**sub_params)
            else:
                for k, v in sub_params.items():
                    if not hasattr(step, k):
                        raise ValueError(f"Invalid parameter {k!r} for step {step_name!r}.")
                    setattr(step, k, v)
        return self

    @staticmethod
    def _fit_transform_step(step: Any, X: Any, y: Any) -> Any:
        if hasattr(step, "fit_transform"):
            sig = inspect.signature(step.fit_transform)
            return step.fit_transform(X, y) if "y" in sig.parameters else step.fit_transform(X)
        sig = inspect.signature(step.fit)
        fitted = step.fit(X, y) if "y" in sig.parameters else step.fit(X)
        return fitted.transform(X)

    def _transform_prefix(self, X: Any) -> Any:
        Xt = X
        for _, step in self.steps[:-1]:
            Xt = step.transform(Xt)
        return Xt

    def fit(self, X: Any, y: Optional[Any] = None) -> "Pipeline":
        """Fit all intermediate transformers and then fit the final step."""
        Xt = X
        for _, step in self.steps[:-1]:
            Xt = self._fit_transform_step(step, Xt, y)
        final = self.steps[-1][1]
        sig = inspect.signature(final.fit)
        if "y" in sig.parameters:
            final.fit(Xt, y)
        else:
            final.fit(Xt)
        return self

    def transform(self, X: Any) -> Any:
        """Apply transform across every step in the pipeline."""
        Xt = X
        for _, step in self.steps:
            Xt = step.transform(Xt)
        return Xt

    def fit_transform(self, X: Any, y: Optional[Any] = None) -> Any:
        """Fit all steps and transform X using the final step."""
        Xt = X
        for _, step in self.steps[:-1]:
            Xt = self._fit_transform_step(step, Xt, y)
        return self._fit_transform_step(self.steps[-1][1], Xt, y)

    def predict(self, X: Any) -> Any:
        """Transform X through intermediate steps and predict with the final estimator."""
        return self.steps[-1][1].predict(self._transform_prefix(X))

    def predict_proba(self, X: Any) -> Any:
        """Transform X and call predict_proba on the final estimator."""
        final = self.steps[-1][1]
        if not hasattr(final, "predict_proba"):
            raise AttributeError(f"{type(final).__name__} does not support predict_proba.")
        return final.predict_proba(self._transform_prefix(X))

    def decision_function(self, X: Any) -> Any:
        """Transform X and call decision_function on the final estimator."""
        final = self.steps[-1][1]
        if not hasattr(final, "decision_function"):
            raise AttributeError(f"{type(final).__name__} does not support decision_function.")
        return final.decision_function(self._transform_prefix(X))

    def score(self, X: Any, y: Any) -> float:
        """Transform X and evaluate the final estimator's score."""
        final = self.steps[-1][1]
        Xt = self._transform_prefix(X)
        if hasattr(final, "score"):
            return float(final.score(Xt, y))
        from .metrics.scores import accuracy, r2

        preds = final.predict(Xt)
        y_arr = getattr(y, "values", y)
        if getattr(final, "task", None) == "classify" or hasattr(final, "predict_proba"):
            return accuracy(y_arr, preds)
        return r2(y_arr, preds)
