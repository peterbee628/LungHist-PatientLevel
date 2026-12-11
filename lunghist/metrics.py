"""Patient-level metrics with bootstrap confidence intervals."""

from typing import Callable, Dict, List, Optional

import numpy as np
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    roc_auc_score,
)


def auc(y: np.ndarray, prob: np.ndarray) -> float:
    """Binary AUC, or macro one-vs-rest AUC for >2 classes."""
    if prob.shape[1] == 2:
        return float(roc_auc_score(y, prob[:, 1]))
    return float(roc_auc_score(y, prob, multi_class="ovr", average="macro",
                               labels=np.arange(prob.shape[1])))


def brier(y: np.ndarray, prob: np.ndarray) -> float:
    """Multi-class Brier score (mean squared error of the probability vector)."""
    onehot = np.eye(prob.shape[1])[y]
    return float(np.mean(np.sum((prob - onehot) ** 2, axis=1)))


def point_metrics(y: np.ndarray, prob: np.ndarray, class_names: List[str]) -> Dict:
    pred = prob.argmax(axis=1)
    k = prob.shape[1]
    cm = confusion_matrix(y, pred, labels=np.arange(k))
    per_class = {}
    for c, name in enumerate(class_names):
        tp = cm[c, c]
        fn = cm[c].sum() - tp
        fp = cm[:, c].sum() - tp
        tn = cm.sum() - tp - fn - fp
        per_class[name] = {
            "n": int(cm[c].sum()),
            "sensitivity": float(tp / (tp + fn)) if tp + fn else float("nan"),
            "specificity": float(tn / (tn + fp)) if tn + fp else float("nan"),
        }
    return {
        "n_patients": int(len(y)),
        "auc": auc(y, prob),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "brier": brier(y, prob),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def bootstrap_ci(
    y: np.ndarray,
    prob: np.ndarray,
    metric: Callable,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> Dict:
    """Percentile CI, resampling PATIENTS stratified by class."""
    rng = np.random.default_rng(seed)
    classes = np.unique(y)
    idx_by_class = [np.flatnonzero(y == c) for c in classes]
    stats = []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(ix, size=len(ix), replace=True) for ix in idx_by_class])
        try:
            stats.append(metric(y[idx], prob[idx]))
        except ValueError:
            continue
    stats = np.asarray(stats)
    return {
        "estimate": float(metric(y, prob)),
        "ci_low": float(np.quantile(stats, alpha / 2)),
        "ci_high": float(np.quantile(stats, 1 - alpha / 2)),
        "n_boot": int(len(stats)),
    }


def paired_bootstrap_difference(
    y: np.ndarray,
    prob_a: np.ndarray,
    prob_b: np.ndarray,
    metric: Callable = auc,
    n_boot: int = 2000,
    seed: int = 0,
) -> Dict:
    """
    Compare two models evaluated on the SAME patients.

    Returns the difference metric(a) - metric(b), its 95% CI and a two-sided
    bootstrap p-value (share of resamples on the other side of zero, x2).
    """
    rng = np.random.default_rng(seed)
    classes = np.unique(y)
    idx_by_class = [np.flatnonzero(y == c) for c in classes]
    diffs = []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(ix, size=len(ix), replace=True) for ix in idx_by_class])
        try:
            diffs.append(metric(y[idx], prob_a[idx]) - metric(y[idx], prob_b[idx]))
        except ValueError:
            continue
    diffs = np.asarray(diffs)
    observed = metric(y, prob_a) - metric(y, prob_b)
    p = 2 * min(np.mean(diffs <= 0), np.mean(diffs >= 0))
    return {
        "difference": float(observed),
        "ci_low": float(np.quantile(diffs, 0.025)),
        "ci_high": float(np.quantile(diffs, 0.975)),
        "p_value": float(min(1.0, p)),
    }


def summarize(y: np.ndarray, prob: np.ndarray, class_names: List[str],
              n_boot: int = 2000, seed: int = 0) -> Dict:
    out = point_metrics(y, prob, class_names)
    out["auc_ci"] = bootstrap_ci(y, prob, auc, n_boot=n_boot, seed=seed)
    out["balanced_accuracy_ci"] = bootstrap_ci(
        y, prob, lambda a, p: balanced_accuracy_score(a, p.argmax(1)), n_boot=n_boot, seed=seed)
    return out
