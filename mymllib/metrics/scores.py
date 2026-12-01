from typing import Any, Tuple, Optional
import numpy as np
import pandas as pd


def _to_numpy(a: Any) -> np.ndarray:
    if isinstance(a, (pd.DataFrame, pd.Series)):
        return a.to_numpy()
    return np.asarray(a)


def mse(y: Any, pred: Any) -> float:
    """Mean Squared Error."""
    y = _to_numpy(y).ravel()
    pred = _to_numpy(pred).ravel()
    return float(np.mean((y - pred) ** 2))


def rmse(y: Any, pred: Any) -> float:
    """Root Mean Squared Error."""
    return float(np.sqrt(mse(y, pred)))


def mae(y: Any, pred: Any) -> float:
    """Mean Absolute Error."""
    y = _to_numpy(y).ravel()
    pred = _to_numpy(pred).ravel()
    return float(np.mean(np.abs(y - pred)))


def r2(y: Any, pred: Any) -> float:
    """R-squared (coefficient of determination)."""
    y = _to_numpy(y).ravel()
    pred = _to_numpy(pred).ravel()
    ss_res = np.sum((y - pred) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    if ss_tot == 0:
        return 0.0
    return float(1.0 - (ss_res / ss_tot))


def accuracy(y: Any, pred: Any) -> float:
    """Classification accuracy."""
    y = _to_numpy(y).ravel()
    pred = _to_numpy(pred).ravel()
    return float(np.mean(y == pred))


def _classification_counts(y: Any, pred: Any) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-class TP, FP, FN, and support counts."""
    y_arr = _to_numpy(y).ravel()
    pred_arr = _to_numpy(pred).ravel()
    classes = np.unique(np.concatenate([y_arr, pred_arr]))
    tp = np.array([np.sum((y_arr == c) & (pred_arr == c)) for c in classes], dtype=float)
    fp = np.array([np.sum((y_arr != c) & (pred_arr == c)) for c in classes], dtype=float)
    fn = np.array([np.sum((y_arr == c) & (pred_arr != c)) for c in classes], dtype=float)
    support = tp + fn
    return classes, tp, fp, fn, support


def _average_metric(values: np.ndarray, tp: np.ndarray, fp: np.ndarray, fn: np.ndarray, support: np.ndarray, average: str, kind: str) -> float:
    if average == "macro":
        return float(np.mean(values)) if len(values) > 0 else 0.0
    if average == "weighted":
        total = float(np.sum(support))
        return float(np.sum(values * support) / total) if total > 0 else 0.0
    if average == "micro":
        tp_sum, fp_sum, fn_sum = float(np.sum(tp)), float(np.sum(fp)), float(np.sum(fn))
        if kind == "precision":
            denom = tp_sum + fp_sum
            return tp_sum / denom if denom > 0 else 0.0
        if kind == "recall":
            denom = tp_sum + fn_sum
            return tp_sum / denom if denom > 0 else 0.0
        denom = 2.0 * tp_sum + fp_sum + fn_sum
        return (2.0 * tp_sum) / denom if denom > 0 else 0.0
    raise ValueError(f"Unsupported average={average!r}. Expected 'binary', 'macro', 'micro', or 'weighted'.")


def precision(y: Any, pred: Any, average: str = "macro", pos_label: Any = 1) -> float:
    """Precision score ('binary', 'macro', 'micro', or 'weighted')."""
    classes, tp, fp, fn, support = _classification_counts(y, pred)
    if average == "binary":
        if len(classes) == 2 and (pos_label in classes):
            idx = int(np.where(classes == pos_label)[0][0])
            denom = tp[idx] + fp[idx]
            return float(tp[idx] / denom) if denom > 0 else 0.0
        average = "macro"
    per_class = np.where((tp + fp) > 0, tp / np.maximum(tp + fp, 1.0), 0.0)
    return _average_metric(per_class, tp, fp, fn, support, average, "precision")


def recall(y: Any, pred: Any, average: str = "macro", pos_label: Any = 1) -> float:
    """Recall score ('binary', 'macro', 'micro', or 'weighted')."""
    classes, tp, fp, fn, support = _classification_counts(y, pred)
    if average == "binary":
        if len(classes) == 2 and (pos_label in classes):
            idx = int(np.where(classes == pos_label)[0][0])
            denom = tp[idx] + fn[idx]
            return float(tp[idx] / denom) if denom > 0 else 0.0
        average = "macro"
    per_class = np.where((tp + fn) > 0, tp / np.maximum(tp + fn, 1.0), 0.0)
    return _average_metric(per_class, tp, fp, fn, support, average, "recall")


def f1(y: Any, pred: Any, average: str = "macro", pos_label: Any = 1) -> float:
    """F1 score ('binary', 'macro', 'micro', or 'weighted')."""
    classes, tp, fp, fn, support = _classification_counts(y, pred)
    if average == "binary":
        if len(classes) == 2 and (pos_label in classes):
            idx = int(np.where(classes == pos_label)[0][0])
            denom = 2.0 * tp[idx] + fp[idx] + fn[idx]
            return float((2.0 * tp[idx]) / denom) if denom > 0 else 0.0
        average = "macro"
    denom = 2.0 * tp + fp + fn
    per_class = np.where(denom > 0, (2.0 * tp) / np.maximum(denom, 1.0), 0.0)
    return _average_metric(per_class, tp, fp, fn, support, average, "f1")


def log_loss(y_true: Any, y_prob: Any, eps: float = 1e-15) -> float:
    """Cross-entropy (log) loss for binary (1D) or multiclass (2D) probabilities."""
    y_arr = _to_numpy(y_true).ravel()
    p_arr = np.clip(_to_numpy(y_prob), eps, 1.0 - eps)

    if p_arr.ndim == 1 or (p_arr.ndim == 2 and p_arr.shape[1] == 1):
        p_1d = p_arr.ravel()
        classes = np.unique(y_arr)
        y_bin = y_arr.astype(float) if np.all(np.isin(classes, [0, 1])) else (y_arr == classes[-1]).astype(float)
        return float(-np.mean(y_bin * np.log(p_1d) + (1.0 - y_bin) * np.log(1.0 - p_1d)))

    classes = np.unique(y_arr)
    n = len(y_arr)
    if np.issubdtype(y_arr.dtype, np.integer) and np.min(y_arr) >= 0 and np.max(y_arr) < p_arr.shape[1]:
        chosen = p_arr[np.arange(n), y_arr.astype(int)]
    else:
        class_map = {c: i for i, c in enumerate(classes)}
        idx = np.array([class_map[v] for v in y_arr], dtype=int)
        chosen = p_arr[np.arange(n), idx]
    return float(-np.mean(np.log(chosen)))


def confusion(y: Any, pred: Any) -> np.ndarray:
    """Confusion matrix where rows are true labels and columns are predicted labels."""
    y = _to_numpy(y).ravel()
    pred = _to_numpy(pred).ravel()
    classes = np.unique(np.concatenate([y, pred]))
    k = len(classes)
    matrix = np.zeros((k, k), dtype=int)
    class_map = {c: i for i, c in enumerate(classes)}

    for true_val, pred_val in zip(y, pred):
        matrix[class_map[true_val], class_map[pred_val]] += 1
    return matrix


def roc_curve(y_true: Any, y_score: Any, pos_label: int = 1) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute Receiver Operating Characteristic (ROC) curve.

    Parameters:
    - y_true: True binary labels (0/1 or class names)
    - y_score: Target probabilities or decision function values
    - pos_label: Label of the positive class

    Returns:
    - fpr: Increasing False Positive Rates (numpy array)
    - tpr: Increasing True Positive Rates (numpy array)
    - thresholds: Decreasing decision thresholds (numpy array)
    """
    y_arr = _to_numpy(y_true).ravel()
    score_arr = _to_numpy(y_score).ravel()

    classes = np.unique(y_arr)
    if len(classes) != 2:
        raise ValueError("ROC curve is only defined for binary classification.")

    target_pos = pos_label if pos_label in classes else classes[1]
    y_bin = (y_arr == target_pos).astype(int)
    n_pos = int(np.sum(y_bin == 1))
    n_neg = int(np.sum(y_bin == 0))

    if n_pos == 0 or n_neg == 0:
        raise ValueError("y_true must contain both positive and negative samples.")

    # Sort descending by score
    desc_idx = np.argsort(score_arr)[::-1]
    y_sorted = y_bin[desc_idx]
    score_sorted = score_arr[desc_idx]

    distinct_mask = np.r_[True, score_sorted[1:] != score_sorted[:-1]]
    threshold_idxs = np.where(distinct_mask)[0]

    tps = np.cumsum(y_sorted)[threshold_idxs]
    fps = (1 + threshold_idxs) - tps

    tps = np.r_[0, tps]
    fps = np.r_[0, fps]
    thresholds = np.r_[score_sorted[0] + 1.0, score_sorted[threshold_idxs]]

    tpr = tps / n_pos
    fpr = fps / n_neg

    return fpr, tpr, thresholds


def auc(x: Any, y: Any) -> float:
    """Compute Area Under the Curve using trapezoidal rule."""
    x_arr = _to_numpy(x).ravel()
    y_arr = _to_numpy(y).ravel()
    if len(x_arr) < 2:
        return 0.0
    dx = np.diff(x_arr)
    return float(np.sum(dx * (y_arr[:-1] + y_arr[1:]) / 2.0))


def roc_auc_score(y_true: Any, y_score: Any, pos_label: int = 1) -> float:
    """Compute Area Under the Receiver Operating Characteristic (ROC AUC) Score."""
    fpr, tpr, _ = roc_curve(y_true, y_score, pos_label=pos_label)
    return auc(fpr, tpr)


def wcss(X: Any, labels: Any, centers: Optional[Any] = None) -> float:
    """Within-cluster sum of squares."""
    X = _to_numpy(X)
    labels = _to_numpy(labels).ravel()
    unique_labels = np.unique(labels)

    total_wcss = 0.0
    for i, c in enumerate(unique_labels):
        cluster_points = X[labels == c]
        if len(cluster_points) == 0:
            continue
        if centers is not None:
            center = centers[i] if i < len(centers) else np.mean(cluster_points, axis=0)
        else:
            center = np.mean(cluster_points, axis=0)
        total_wcss += np.sum((cluster_points - center) ** 2)
    return float(total_wcss)


def silhouette(X: Any, labels: Any) -> float:
    """Silhouette score for clustering quality."""
    X = _to_numpy(X)
    labels = _to_numpy(labels).ravel()
    unique_labels = np.unique(labels)
    n_samples = X.shape[0]

    if len(unique_labels) <= 1 or len(unique_labels) >= n_samples:
        return 0.0

    X_sq = np.sum(X ** 2, axis=1, keepdims=True)
    dists = np.sqrt(np.maximum(0.0, X_sq + X_sq.T - 2.0 * X @ X.T))

    s_scores = np.zeros(n_samples)
    for i in range(n_samples):
        c_i = labels[i]
        same_cluster = (labels == c_i)
        if np.sum(same_cluster) <= 1:
            s_scores[i] = 0.0
            continue

        a_i = np.sum(dists[i, same_cluster]) / (np.sum(same_cluster) - 1)

        b_i = np.inf
        for other_c in unique_labels:
            if other_c == c_i:
                continue
            other_cluster = (labels == other_c)
            if np.sum(other_cluster) == 0:
                continue
            mean_dist = np.mean(dists[i, other_cluster])
            if mean_dist < b_i:
                b_i = mean_dist

        max_ab = max(a_i, b_i)
        s_scores[i] = (b_i - a_i) / max_ab if max_ab > 0 else 0.0

    return float(np.mean(s_scores))
