"""Classification metrics (numpy + scikit-learn only; no torch needed)."""
from __future__ import annotations

from typing import Dict, Sequence

import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)


def binary_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    y_pred = (y_prob >= threshold).astype(int)
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    out["roc_auc"] = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else float("nan")
    return out


def binary_confusion(y_true, y_prob, threshold: float = 0.5) -> np.ndarray:
    """[[TN, FP], [FN, TP]]"""
    return confusion_matrix(y_true, (np.asarray(y_prob) >= threshold).astype(int), labels=[0, 1])


def multilabel_metrics(y_true: np.ndarray, y_prob: np.ndarray, names: Sequence[str],
                       threshold: float = 0.5) -> Dict[str, float]:
    """Per-class AUC + macro averages. Classes with a single label value are skipped."""
    y_pred = (y_prob >= threshold).astype(int)
    aucs = {}
    for i, n in enumerate(names):
        if len(np.unique(y_true[:, i])) > 1:
            aucs[n] = float(roc_auc_score(y_true[:, i], y_prob[:, i]))
    return {
        "macro_auc": float(np.mean(list(aucs.values()))) if aucs else float("nan"),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "per_class_auc": aucs,
    }
