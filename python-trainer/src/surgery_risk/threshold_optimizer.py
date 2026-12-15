"""Deterministic F1 threshold selection and classification metrics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score


@dataclass(frozen=True)
class ThresholdResult:
    threshold: float
    f1: float
    precision: float
    recall: float
    confusion_matrix: dict[str, int]


def evaluate_threshold(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
) -> ThresholdResult:
    labels = (np.asarray(probabilities) >= threshold).astype(int)
    truth = np.asarray(y_true, dtype=int)
    tn, fp, fn, tp = confusion_matrix(truth, labels, labels=[0, 1]).ravel()
    return ThresholdResult(
        threshold=float(threshold),
        f1=float(f1_score(truth, labels, zero_division=0)),
        precision=float(precision_score(truth, labels, zero_division=0)),
        recall=float(recall_score(truth, labels, zero_division=0)),
        confusion_matrix={"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    )


def optimize_f1_threshold(
    y_true: np.ndarray,
    probabilities: np.ndarray,
) -> ThresholdResult:
    """Find the reproducible best F1 threshold.

    Candidates are all distinct OOF probabilities plus 0 and 1. Ties are
    resolved by choosing the threshold closest to 0.5, then the lower value.
    Classification consistently uses ``probability >= threshold``.
    """
    truth = np.asarray(y_true, dtype=int)
    scores = np.asarray(probabilities, dtype=float)
    if truth.ndim != 1 or scores.ndim != 1 or truth.shape != scores.shape:
        raise ValueError("y_true and probabilities must be one-dimensional arrays of equal length")
    if truth.size == 0:
        raise ValueError("Cannot optimize a threshold for empty arrays")
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("probabilities must contain only finite values in [0, 1]")
    if not set(np.unique(truth)).issubset({0, 1}):
        raise ValueError("y_true must contain only 0 and 1")

    candidates = np.unique(np.concatenate(([0.0, 1.0], scores)))
    # One sort replaces a full sklearn evaluation for every candidate. Equal
    # scores enter together, preserving the >= rule and the original tie key.
    order = np.argsort(scores, kind="stable")
    prefix = np.concatenate(([0], np.cumsum(truth[order], dtype=np.int64)))
    cut = np.searchsorted(scores[order], candidates, side="left")
    tp = prefix[-1] - prefix[cut]
    fp = len(scores) - cut - tp
    fn = prefix[-1] - tp
    denominator = 2 * tp + fp + fn
    f1 = np.divide(2 * tp, denominator, out=np.zeros(len(candidates)), where=denominator != 0)
    best = min(range(len(candidates)),
               key=lambda i: (-f1[i], abs(candidates[i] - 0.5), candidates[i]))
    return evaluate_threshold(truth, scores, float(candidates[best]))

