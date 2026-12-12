"""Segmentation metrics (numpy only)."""
from __future__ import annotations

import numpy as np


def dice_coefficient(pred: np.ndarray, target: np.ndarray, eps: float = 1e-7) -> float:
    """Dice Similarity Coefficient = 2|A∩B| / (|A| + |B|), for binary masks."""
    p, t = pred.astype(bool), target.astype(bool)
    inter = np.logical_and(p, t).sum()
    return float((2.0 * inter + eps) / (p.sum() + t.sum() + eps))


def iou(pred: np.ndarray, target: np.ndarray, eps: float = 1e-7) -> float:
    p, t = pred.astype(bool), target.astype(bool)
    inter = np.logical_and(p, t).sum()
    union = np.logical_or(p, t).sum()
    return float((inter + eps) / (union + eps))


def mean_dice(preds, targets) -> float:
    return float(np.mean([dice_coefficient(p, t) for p, t in zip(preds, targets)]))
