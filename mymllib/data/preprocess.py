from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ..base import BaseEstimator, TransformerMixin


def _extract_values(X: Any) -> Tuple[np.ndarray, bool, bool]:
    """Return ndarray view alongside flags indicating DataFrame or Series input."""
    is_df = isinstance(X, pd.DataFrame)
    is_series = isinstance(X, pd.Series)
    vals = X.values if (is_df or is_series) else np.asarray(X)
    return vals, is_df, is_series


def _restore_like(res: np.ndarray, orig: Any, is_df: bool, is_series: bool) -> Any:
    """Restore pandas DataFrame/Series metadata when original input was pandas."""
    if is_df:
        return pd.DataFrame(res, index=orig.index, columns=orig.columns)
    if is_series:
        return pd.Series(res, index=orig.index, name=orig.name)
    return res


class Scaler(BaseEstimator, TransformerMixin):
    """Standardization (zero mean, unit variance): (x - mean) / std."""

    def __init__(self) -> None:
        self.mean: Optional[np.ndarray] = None
        self.std: Optional[np.ndarray] = None

    def fit(self, X: Any) -> "Scaler":
        """Compute the mean and std to be used for later scaling."""
        vals, _, _ = _extract_values(X)
        self.mean = np.mean(vals, axis=0)
        self.std = np.std(vals, axis=0)
        return self

    def transform(self, X: Any) -> Any:
        """Perform standardization by centering and scaling."""
        if self.mean is None or self.std is None:
            raise ValueError("Call .fit() or .fit_transform() before calling .transform().")

        vals, is_df, is_series = _extract_values(X)
        std_safe = np.where(self.std == 0, 1.0, self.std)
        res = (vals - self.mean) / std_safe
        res = np.where(self.std == 0, 0.0, res)
        return _restore_like(res, X, is_df, is_series)

    def inverse_transform(self, X: Any) -> Any:
        """Scale back the data to the original representation."""
        if self.mean is None or self.std is None:
            raise ValueError("Call .fit() or .fit_transform() first.")

        vals, is_df, is_series = _extract_values(X)
        res = vals * self.std + self.mean
        return _restore_like(res, X, is_df, is_series)


class Normalizer(BaseEstimator, TransformerMixin):
    """Min-max scaling to range [0, 1]: (x - min) / (max - min)."""

    def __init__(self) -> None:
        self.min: Optional[np.ndarray] = None
        self.max: Optional[np.ndarray] = None

    def fit(self, X: Any) -> "Normalizer":
        """Compute the minimum and maximum to be used for later scaling."""
        vals, _, _ = _extract_values(X)
        self.min = np.min(vals, axis=0)
        self.max = np.max(vals, axis=0)
        return self

    def transform(self, X: Any) -> Any:
        """Scale features of X to range [0, 1]."""
        if self.min is None or self.max is None:
            raise ValueError("Call .fit() or .fit_transform() before calling .transform().")

        vals, is_df, is_series = _extract_values(X)
        diff = self.max - self.min
        diff_safe = np.where(diff == 0, 1.0, diff)
        res = (vals - self.min) / diff_safe
        res = np.where(diff == 0, 0.0, res)
        return _restore_like(res, X, is_df, is_series)

    def inverse_transform(self, X: Any) -> Any:
        """Scale back the data to the original representation."""
        if self.min is None or self.max is None:
            raise ValueError("Call .fit() or .fit_transform() first.")

        vals, is_df, is_series = _extract_values(X)
        res = vals * (self.max - self.min) + self.min
        return _restore_like(res, X, is_df, is_series)


class SimpleImputer(BaseEstimator, TransformerMixin):
    """Missing value imputation ('mean', 'median', 'most_frequent', 'constant')."""

    def __init__(self, strategy: str = "mean", fill_value: Any = None) -> None:
        valid = ("mean", "median", "most_frequent", "constant")
        if strategy not in valid:
            raise ValueError(f"strategy must be one of {valid}, got {strategy!r}.")
        self.strategy = strategy
        self.fill_value = fill_value
        self.statistics_: Optional[np.ndarray] = None

    def fit(self, X: Any) -> "SimpleImputer":
        """Learn per-column fill statistics from X."""
        vals, _, _ = _extract_values(X)
        was_1d = vals.ndim == 1
        arr = vals.reshape(-1, 1) if was_1d else vals
        n_cols = arr.shape[1]
        stats: List[Any] = []

        for col_idx in range(n_cols):
            col = arr[:, col_idx]
            if self.strategy == "constant":
                stats.append(0 if self.fill_value is None else self.fill_value)
                continue

            mask = pd.isna(col)
            valid_vals = col[~mask]
            if len(valid_vals) == 0:
                raise ValueError(f"Column {col_idx} contains only missing values.")

            if self.strategy == "mean":
                stats.append(float(np.mean(valid_vals.astype(float))))
            elif self.strategy == "median":
                stats.append(float(np.median(valid_vals.astype(float))))
            else:  # most_frequent
                unique, counts = np.unique(valid_vals, return_counts=True)
                stats.append(unique[int(np.argmax(counts))])

        self.statistics_ = np.array(stats, dtype=object)
        return self

    def transform(self, X: Any) -> Any:
        """Replace missing values in X with the learned statistics."""
        if self.statistics_ is None:
            raise ValueError("Call .fit() or .fit_transform() before calling .transform().")

        vals, is_df, is_series = _extract_values(X)
        was_1d = vals.ndim == 1
        out = np.array(vals, copy=True)
        if was_1d:
            out = out.reshape(-1, 1)

        for col_idx, fill in enumerate(self.statistics_):
            col = out[:, col_idx]
            mask = pd.isna(col)
            if np.any(mask):
                out[mask, col_idx] = fill

        if was_1d:
            out = out.ravel()
        return _restore_like(out, X, is_df, is_series)


class OrdinalEncoder(BaseEstimator, TransformerMixin):
    """Encode categorical feature columns into integer codes [0..K-1]."""

    def __init__(self, handle_unknown: str = "error", unknown_value: int = -1) -> None:
        if handle_unknown not in ("error", "use_encoded_value"):
            raise ValueError("handle_unknown must be 'error' or 'use_encoded_value'.")
        self.handle_unknown = handle_unknown
        self.unknown_value = unknown_value
        self.categories_: Optional[List[List[Any]]] = None

    def fit(self, X: Any) -> "OrdinalEncoder":
        """Discover sorted unique categories for each feature column."""
        vals, _, _ = _extract_values(X)
        arr = vals.reshape(-1, 1) if vals.ndim == 1 else vals
        self.categories_ = []
        for col_idx in range(arr.shape[1]):
            uniq = sorted(set(arr[:, col_idx].tolist()), key=lambda v: str(v))
            self.categories_.append(uniq)
        return self

    def transform(self, X: Any) -> Any:
        """Map categories in X to integer codes."""
        if self.categories_ is None:
            raise ValueError("Call .fit() or .fit_transform() before calling .transform().")

        vals, is_df, is_series = _extract_values(X)
        was_1d = vals.ndim == 1
        arr = vals.reshape(-1, 1) if was_1d else vals
        out: np.ndarray = np.zeros(arr.shape, dtype=int)

        for col_idx, cats in enumerate(self.categories_):
            mapping = {cat: i for i, cat in enumerate(cats)}
            for row_idx, val in enumerate(arr[:, col_idx]):
                if val in mapping:
                    out[row_idx, col_idx] = mapping[val]
                elif self.handle_unknown == "use_encoded_value":
                    out[row_idx, col_idx] = self.unknown_value
                else:
                    raise ValueError(f"Unknown category {val!r} found in column {col_idx}.")

        if was_1d:
            out = out.ravel()
        return _restore_like(out, X, is_df, is_series)


class Encoder(BaseEstimator):
    """One-hot encoding for categorical columns."""

    def __init__(self) -> None:
        self.categories: Optional[list] = None

    def fit(self, data: pd.DataFrame, col: str) -> "Encoder":
        """Discover unique categories in specified column."""
        if not isinstance(data, pd.DataFrame):
            raise ValueError("data must be a pandas DataFrame.")
        self.categories = list(pd.unique(data[col]))
        return self

    def fit_transform(self, data: pd.DataFrame, col: str) -> pd.DataFrame:
        """Fit to categorical column, then return one-hot encoded DataFrame."""
        return self.fit(data, col).transform(data, col)

    def transform(self, data: pd.DataFrame, col: str) -> pd.DataFrame:
        """Transform categorical column into one-hot binary columns."""
        if self.categories is None:
            raise ValueError("Call .fit() or .fit_transform() before calling .transform().")
        if not isinstance(data, pd.DataFrame):
            raise ValueError("data must be a pandas DataFrame.")

        df = data.copy()
        col_idx = int(df.columns.get_loc(col))  # type: ignore

        encoded_cols = {}
        for cat in self.categories:
            encoded_cols[f"{col}_{cat}"] = (df[col] == cat).astype(int)

        encoded_df = pd.DataFrame(encoded_cols, index=df.index)
        left = df.iloc[:, :col_idx]
        right = df.iloc[:, col_idx + 1 :]
        return pd.concat([left, encoded_df, right], axis=1)


class LabelEncoder(BaseEstimator, TransformerMixin):
    """Convert labels to integers [0, 1, ..., K-1]."""

    def __init__(self) -> None:
        self.classes: Optional[np.ndarray] = None
        self.mapping: Optional[Dict[Any, int]] = None

    def fit(self, y: Any) -> "LabelEncoder":
        """Fit label encoder to classes."""
        y_arr = np.asarray(y)
        self.classes = np.unique(y_arr)
        self.mapping = {label: i for i, label in enumerate(self.classes)}
        return self

    def transform(self, y: Any) -> np.ndarray:
        """Transform labels to normalized integer encoding."""
        if self.mapping is None:
            raise ValueError("Call .fit() or .fit_transform() before calling .transform().")
        y_arr = np.asarray(y)
        return np.array([self.mapping[val] for val in y_arr])

    def inverse(self, y_encoded: Any) -> np.ndarray:
        """Transform integer labels back to original class names."""
        if self.classes is None:
            raise ValueError("Call .fit() or .fit_transform() first.")
        y_arr = np.asarray(y_encoded, dtype=int)
        return self.classes[y_arr]

    inverse_transform = inverse


def split(
    X: Any,
    y: Any,
    test: float = 0.2,
    test_size: Optional[float] = None,
    stratify: Optional[Any] = None,
    seed: Optional[int] = None,
) -> Tuple[Any, Any, Any, Any]:
    """Train/test split with optional test_size alias and stratified sampling."""
    if len(X) != len(y):
        raise ValueError("X and y must have the same number of rows.")

    frac = float(test if test_size is None else test_size)
    if not 0.0 < frac < 1.0:
        raise ValueError(f"test/test_size must be strictly between 0 and 1, got {frac}.")

    n_samples = len(X)
    rng = np.random.default_rng(seed)

    if stratify is not None:
        strat_arr = np.asarray(stratify).ravel()
        if len(strat_arr) != n_samples:
            raise ValueError("stratify must have the same length as X and y.")
        train_parts: List[np.ndarray] = []
        test_parts: List[np.ndarray] = []
        for cls in np.unique(strat_arr):
            cls_idx = rng.permutation(np.where(strat_arr == cls)[0])
            n_cls_test = max(1, int(round(len(cls_idx) * frac))) if len(cls_idx) > 1 else 0
            if n_cls_test >= len(cls_idx):
                n_cls_test = max(0, len(cls_idx) - 1)
            test_parts.append(cls_idx[:n_cls_test])
            train_parts.append(cls_idx[n_cls_test:])
        train_idx = rng.permutation(np.concatenate(train_parts))
        test_idx = rng.permutation(np.concatenate(test_parts))
    else:
        indices = rng.permutation(n_samples)
        n_test = int(n_samples * frac)
        split_idx = n_samples - n_test
        train_idx = indices[:split_idx]
        test_idx = indices[split_idx:]

    def slice_data(data: Any, idx: np.ndarray) -> Any:
        if isinstance(data, (pd.DataFrame, pd.Series)):
            return data.iloc[idx]
        return np.asarray(data)[idx]

    return slice_data(X, train_idx), slice_data(X, test_idx), slice_data(y, train_idx), slice_data(y, test_idx)


def xy(data: pd.DataFrame, target: str) -> Tuple[pd.DataFrame, pd.Series]:
    """Split DataFrame into features X and target y."""
    if not isinstance(data, pd.DataFrame):
        raise ValueError("data must be a pandas DataFrame.")
    if target not in data.columns:
        raise KeyError(f"Target column '{target}' not found in DataFrame.")

    X = data.drop(columns=[target])
    y = data[target]
    return X, y
