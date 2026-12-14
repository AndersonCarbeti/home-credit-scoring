"""Business cost of credit decisions.

A false negative (a client who defaults but was approved) costs about ten times
more than a false positive (a good client who was refused): the bank loses the
capital instead of the margin. The original project used the same 10:1 ratio.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import confusion_matrix, roc_auc_score

COST_FN = 10.0
COST_FP = 1.0
THRESHOLD_GRID = np.round(np.arange(0.0, 1.0001, 0.001), 3)


def business_cost(y_true, y_pred, cost_fn: float = COST_FN, cost_fp: float = COST_FP) -> float:
    """Total cost of the decisions: ``cost_fn * FN + cost_fp * FP``."""
    _, fp, fn, _ = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return float(cost_fn * fn + cost_fp * fp)


def find_best_threshold(y_true, proba, grid: np.ndarray = THRESHOLD_GRID) -> tuple[float, float]:
    """Threshold on the default probability that minimises the business cost.

    Vectorised: sorts the probabilities once instead of building one confusion
    matrix per threshold. Returns ``(threshold, total cost)``.
    """
    y_true = np.asarray(y_true).astype(int)
    proba = np.asarray(proba, dtype=float)
    order = np.argsort(proba)
    proba_sorted, y_sorted = proba[order], y_true[order]
    # Clients refused at threshold t are those with proba >= t.
    below = np.searchsorted(proba_sorted, grid, side="left")
    positives_below = np.concatenate([[0], np.cumsum(y_sorted)])[below]
    negatives_below = below - positives_below
    fn = positives_below
    fp = (len(y_true) - y_true.sum()) - negatives_below
    costs = COST_FN * fn + COST_FP * fp
    best = int(np.argmin(costs))
    return float(grid[best]), float(costs[best])


def business_scorer(estimator, X, y) -> float:
    """Scikit-learn scorer: minus the cost per client at the best threshold of the fold."""
    proba = estimator.predict_proba(X)[:, 1]
    _, cost = find_best_threshold(y, proba)
    return -cost / len(y)


def cost_report(y_true, proba, threshold: float) -> dict[str, float]:
    """Business cost and classification metrics at a given threshold."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = (np.asarray(proba) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    auc = roc_auc_score(y_true, proba) if len(np.unique(proba)) > 1 else 0.5
    return {
        "threshold": float(threshold),
        "cost_per_client": float((COST_FN * fn + COST_FP * fp) / len(y_true)),
        "auc": float(auc),
        "recall_defaults": float(tp / (tp + fn)) if tp + fn else 0.0,
        "precision_defaults": float(tp / (tp + fp)) if tp + fp else 0.0,
        "refusal_rate": float(y_pred.mean()),
        "fn": int(fn),
        "fp": int(fp),
    }
