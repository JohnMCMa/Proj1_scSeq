"""Evaluation metrics required by the project spec.

Implements, in NumPy only (fast, deterministic, no sklearn dependency for the
core math):
  * macro-F1
  * per-class recall (and rare-type recall)
  * expected calibration error (ECE) and Brier score

These are the headline metrics the spec names: "macro-F1 and rare-type recall;
calibration". Keeping them dependency-light means the golden-data pytest suite
runs in milliseconds and in CI without a deep-learning stack. A sklearn-backed
cross-check lives in the tests to confirm the NumPy implementations agree.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

__all__ = [
    "macro_f1",
    "per_class_recall",
    "rare_type_recall",
    "expected_calibration_error",
    "brier_score",
]


def _as_labels(x) -> np.ndarray:
    return np.asarray(x)


def macro_f1(y_true: Sequence, y_pred: Sequence) -> float:
    """Unweighted mean of per-class F1 scores.

    Classes are the union of those present in ``y_true`` and ``y_pred``. A class
    with no true positives and no positive predictions contributes F1 = 0
    (standard convention); this is documented so the metric is unambiguous.
    """
    y_true = _as_labels(y_true)
    y_pred = _as_labels(y_pred)
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have the same shape")

    labels = np.unique(np.concatenate([y_true, y_pred]))
    f1s: list[float] = []
    for c in labels:
        tp = int(np.sum((y_pred == c) & (y_true == c)))
        fp = int(np.sum((y_pred == c) & (y_true != c)))
        fn = int(np.sum((y_pred != c) & (y_true == c)))
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )
        f1s.append(f1)
    return float(np.mean(f1s)) if f1s else 0.0


def per_class_recall(y_true: Sequence, y_pred: Sequence) -> dict:
    """Return ``{class_label: recall}`` for every class present in ``y_true``."""
    y_true = _as_labels(y_true)
    y_pred = _as_labels(y_pred)
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have the same shape")

    out: dict = {}
    for c in np.unique(y_true):
        support = int(np.sum(y_true == c))
        hit = int(np.sum((y_pred == c) & (y_true == c)))
        out[str(c)] = hit / support if support > 0 else 0.0
    return out


def rare_type_recall(
    y_true: Sequence,
    y_pred: Sequence,
    max_support: int = 50,
) -> float:
    """Mean recall over classes whose support in ``y_true`` is <= ``max_support``.

    This is the "rare-type recall" the spec asks for: it surfaces whether a model
    collapses rare immune populations that macro-F1 (over all classes) can hide.
    Returns 0.0 if no rare classes are present.
    """
    y_true = _as_labels(y_true)
    y_pred = _as_labels(y_pred)
    recalls = per_class_recall(y_true, y_pred)
    rare = []
    for c in np.unique(y_true):
        support = int(np.sum(y_true == c))
        if support <= max_support:
            rare.append(recalls[str(c)])
    return float(np.mean(rare)) if rare else 0.0


def expected_calibration_error(
    y_true: Sequence,
    y_prob: np.ndarray,
    n_bins: int = 15,
) -> float:
    """Expected calibration error for the predicted class of ``y_prob``.

    ``y_prob`` is (n_samples, n_classes) predicted probabilities. We take the
    max probability as the confidence of the argmax prediction and bin by that
    confidence. ECE is the support-weighted mean |accuracy - confidence|.
    """
    y_true = _as_labels(y_true)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    if y_prob.ndim != 2:
        raise ValueError("y_prob must be 2D (n_samples, n_classes)")
    if y_prob.shape[0] != y_true.shape[0]:
        raise ValueError("y_prob and y_true must have the same number of samples")

    conf = y_prob.max(axis=1)
    pred = y_prob.argmax(axis=1)
    correct = (pred == y_true).astype(np.float64)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        # last bin is closed on both ends
        if i == n_bins - 1:
            mask = (conf >= lo) & (conf <= hi)
        else:
            mask = (conf >= lo) & (conf < hi)
        if mask.sum() == 0:
            continue
        bin_acc = correct[mask].mean()
        bin_conf = conf[mask].mean()
        ece += (mask.sum() / n) * abs(bin_acc - bin_conf)
    return float(ece)


def brier_score(y_true: Sequence, y_prob: np.ndarray) -> float:
    """Mean Brier score over the predicted class.

    ``Brier = mean( (p_correct - 1)^2 )`` where ``p_correct`` is the predicted
    probability assigned to the true class. Lower is better.

    ``y_true`` holds integer class codes. Codes in ``0..n_classes-1`` index
    ``y_prob``'s columns. Codes OUTSIDE that range denote classes the model
    cannot predict (no output column exists — e.g. a cell type absent from every
    training donor); those samples contribute ``p_correct = 0``, i.e. the
    worst-case ``(p_correct - 1)^2 = 1.0``. This is the project's
    abstention-as-error convention applied to evaluation (decision 2026-12-11):
    a class the model structurally cannot represent is counted as a guaranteed
    miss, never silently dropped. The previous guard required the truth codes to
    be exactly ``0..n_classes-1`` (dense), which wrongly rejected a legitimate
    donor split whose test set lacked a training class.
    """
    y_true = _as_labels(y_true)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    if y_prob.ndim != 2:
        raise ValueError("y_prob must be 2D (n_samples, n_classes)")
    if y_prob.shape[0] != y_true.shape[0]:
        raise ValueError("y_prob and y_true must have the same number of samples")

    # gather the probability assigned to the true class for each sample
    n_classes = y_prob.shape[1]
    codes = y_true.astype(int)
    in_range = (codes >= 0) & (codes < n_classes)
    p_correct = np.zeros(len(codes), dtype=np.float64)
    if in_range.any():
        p_correct[in_range] = y_prob[np.arange(len(codes))[in_range], codes[in_range]]
    return float(np.mean((p_correct - 1.0) ** 2))