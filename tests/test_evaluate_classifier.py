"""Encoding-alignment regression tests for ``evaluate_classifier``.

The 2026-12-11 label-space bug: ``evaluate_classifier`` encoded the TEST labels
in isolation (codes 0..K-1, K = unique test classes) while the predicted-
probability columns live in the TRAIN class space (``clf.classes``). Whenever the
test label set differed from the train label set — which a small donor-split test
set does routinely — this caused two failures:

  1. ``brier_score`` raised (its dense-encoding guard required truth codes to be
     exactly 0..n_classes-1), crashing the transfer driver mid-row-matrix; and
  2. ``macro_f1`` / ``rare_type_recall`` / ``expected_calibration_error``
     compared MISALIGNED code spaces, silently emitting wrong numbers.

Fix: truth is encoded in the classifier's class space (callers pass
``clf.classes``); test-only labels (a cell type absent from every train donor —
the model structurally cannot predict it) receive the sentinel code ``n_classes``
and are counted as guaranteed misses in every metric, per the project's
abstention-as-error convention (decision 2026-12-11).

These tests run in the deterministic 3.9 test venv (and CI): no torch/scvi.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from run_evaluation import evaluate_classifier  # noqa: E402


def test_missing_train_class_does_not_crash():
    """Train classes [A,B,C]; the test split lacks B. Old code: brier raised."""
    y_true = np.array(["A", "A", "C", "C"])
    # y_prob columns are [A, B, C]; predictions deterministic (argmax = truth)
    y_prob = np.array([
        [0.90, 0.05, 0.05],  # A
        [0.80, 0.10, 0.10],  # A
        [0.10, 0.10, 0.80],  # C
        [0.05, 0.05, 0.90],  # C
    ])
    m = evaluate_classifier(y_true, y_prob, classes=["A", "B", "C"])
    # B is a train class but never appears in truth; A and C are perfectly called
    assert m["macro_f1"] == pytest.approx(1.0)
    assert m["n_classes"] == 3


def test_test_only_class_counts_as_guaranteed_miss():
    """Train classes [A,B,C]; test has D (unseen) -> sentinel -> guaranteed miss."""
    y_true = np.array(["A", "D", "D"])
    y_prob = np.array([
        [0.90, 0.05, 0.05],  # A, called correctly
        [0.50, 0.30, 0.20],  # D cell; best the model can do is A
        [0.40, 0.30, 0.30],  # D cell
    ])
    m = evaluate_classifier(y_true, y_prob, classes=["A", "B", "C"])
    # D is unrepresentable -> macro-F1 dragged below 1
    assert m["macro_f1"] < 1.0
    # D cells contribute p_correct=0 -> (0-1)^2 = 1.0 each; A cell (0.9-1)^2
    expected_brier = ((0.90 - 1.0) ** 2 + 1.0 + 1.0) / 3
    assert m["brier"] == pytest.approx(expected_brier, abs=1e-3)


def test_classes_none_legacy_path_still_works_when_sets_equal():
    """Backward compat: eval label set == train label set -> legacy encoding aligns."""
    y_true = np.array(["A", "B", "C"])
    y_prob = np.eye(3) * 0.9 + 0.05
    m = evaluate_classifier(y_true, y_prob)  # classes=None (legacy path)
    assert m["macro_f1"] == pytest.approx(1.0)
    assert m["n_classes"] == 3


def test_passed_classes_matches_legacy_when_sets_equal():
    """The fix must NOT change headline numbers: when the test label set equals
    the train label set, passing classes yields identical metrics to legacy."""
    y_true = np.array(["A", "B", "C", "A"])
    y_prob = np.array([
        [0.80, 0.10, 0.10],
        [0.10, 0.80, 0.10],
        [0.10, 0.10, 0.80],
        [0.60, 0.20, 0.20],
    ])
    m_legacy = evaluate_classifier(y_true, y_prob)  # classes=None
    m_fixed = evaluate_classifier(y_true, y_prob, classes=["A", "B", "C"])
    assert m_legacy == m_fixed
