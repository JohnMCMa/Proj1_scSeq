"""Tests for evaluation metrics (macro-F1, rare-type recall, calibration).

Each NumPy implementation is cross-checked against scikit-learn where a
sklearn equivalent exists, so the custom math is validated independently.
"""

from __future__ import annotations

import numpy as np
import pytest

from scseqfm.metrics import (
    macro_f1,
    per_class_recall,
    rare_type_recall,
    expected_calibration_error,
    brier_score,
)


class TestMacroF1:
    def test_perfect_prediction(self):
        y = np.array([0, 0, 1, 1, 2, 2])
        assert macro_f1(y, y) == pytest.approx(1.0)

    def test_all_wrong(self):
        y_true = np.array([0, 0, 0, 0])
        y_pred = np.array([1, 1, 1, 1])
        assert macro_f1(y_true, y_pred) == pytest.approx(0.0)

    def test_matches_sklearn(self):
        from sklearn.metrics import f1_score

        rng = np.random.default_rng(0)
        y_true = rng.integers(0, 4, size=200)
        y_pred = rng.integers(0, 4, size=200)
        ours = macro_f1(y_true, y_pred)
        theirs = f1_score(y_true, y_pred, average="macro")
        assert ours == pytest.approx(theirs, abs=1e-9)

    def test_shape_mismatch_raises(self):
        with pytest.raises(ValueError):
            macro_f1(np.array([0, 1]), np.array([0]))


class TestPerClassRecall:
    def test_matches_sklearn(self):
        from sklearn.metrics import recall_score

        rng = np.random.default_rng(1)
        y_true = rng.integers(0, 3, size=150)
        y_pred = rng.integers(0, 3, size=150)
        ours = per_class_recall(y_true, y_pred)
        for c in np.unique(y_true):
            theirs = recall_score(y_true, y_pred, labels=[c], average="macro", zero_division=0)
            assert ours[str(c)] == pytest.approx(theirs, abs=1e-9)


class TestRareTypeRecall:
    def test_rare_classes_isolated(self):
        # class 2 is rare (support 2); predictions get it right once
        y_true = np.array([0] * 90 + [1] * 8 + [2] * 2)
        y_pred = np.array([0] * 90 + [1] * 8 + [2, 0])  # one of two rare correct
        r = rare_type_recall(y_true, y_pred, max_support=5)
        # rare class 2 recall = 1/2 = 0.5; only class 2 qualifies as rare
        assert r == pytest.approx(0.5)

    def test_no_rare_classes_returns_zero(self):
        y = np.array([0] * 100 + [1] * 100)
        assert rare_type_recall(y, y, max_support=5) == 0.0


class TestCalibration:
    def test_perfect_calibration_low_ece(self):
        # confident and correct -> low ECE
        y_true = np.array([0, 1, 0, 1])
        y_prob = np.array([
            [0.99, 0.01],
            [0.01, 0.99],
            [0.99, 0.01],
            [0.01, 0.99],
        ])
        assert expected_calibration_error(y_true, y_prob) < 0.05

    def test_brier_perfect(self):
        y_true = np.array([0, 1])
        y_prob = np.array([[1.0, 0.0], [0.0, 1.0]])
        assert brier_score(y_true, y_prob) == pytest.approx(0.0)

    def test_brier_worst(self):
        y_true = np.array([0, 1])
        y_prob = np.array([[0.0, 1.0], [1.0, 0.0]])
        assert brier_score(y_true, y_prob) == pytest.approx(1.0)

    def test_brier_matches_sklearn(self):
        from sklearn.metrics import brier_score_loss

        rng = np.random.default_rng(2)
        n = 100
        y_true = rng.integers(0, 2, size=n)
        y_prob = rng.random(size=(n, 2))
        y_prob = y_prob / y_prob.sum(axis=1, keepdims=True)
        ours = brier_score(y_true, y_prob)
        # sklearn brier_score_loss is binary; compute mean over both classes
        p0 = y_prob[:, 0]
        binary = (y_true == 0).astype(float)
        theirs = brier_score_loss(binary, p0)
        assert ours == pytest.approx(theirs, abs=1e-9)

    def test_brier_out_of_range_labels_count_as_misses(self):
        # 2026-12-11 contract change: truth codes outside 0..n_classes-1 denote
        # classes the model cannot predict (no output column). They contribute
        # p_correct=0 -> worst-case (p-1)^2 = 1.0. The old dense-encoding guard
        # wrongly rejected a donor split whose test set lacked a training class.
        b = brier_score(np.array([5, 6]), np.array([[0.5, 0.5], [0.5, 0.5]]))
        assert b == pytest.approx(1.0)

    def test_brier_partial_label_set_does_not_raise(self):
        # A test split missing a training class is valid: codes are a subset of
        # 0..n_classes-1, no raise, only present columns are gathered.
        y_true = np.array([0, 0, 1])  # class 2 absent from truth
        y_prob = np.array([[0.8, 0.1, 0.1],
                           [0.7, 0.2, 0.1],
                           [0.1, 0.8, 0.1]])
        b = brier_score(y_true, y_prob)  # must not raise
        expected = ((0.8 - 1) ** 2 + (0.7 - 1) ** 2 + (0.8 - 1) ** 2) / 3
        assert b == pytest.approx(expected)