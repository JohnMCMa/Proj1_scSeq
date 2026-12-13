#!/usr/bin/env python3
"""Evaluation harness: donor-grouped splits -> model embeddings -> metrics.

Answers the headline question: how much protein-defined immune structure does an
RNA-only latent space (scVI) recover vs a multimodal one (totalVI), scored
against the author's celltype.l1 labels on donor-held-out splits?

Design:
  * Splits: ``splits.donor_split`` (no donor leakage). Train on train-donors,
    evaluate on test-donors.
  * Models: VIAdapter(modality='rna') = scVI; VIAdapter(modality='multimodal')
    = totalVI. Each produces a latent space; a seeded LogisticRegression maps
    latent -> class probabilities (the scVI/totalVI + LogReg baseline).
  * Baseline comparison: our GMM gating (gate_panel + gate_l1_labels) scored the
    same way, so all rows are comparable.
  * Metrics: macro-F1, rare-type recall, ECE, Brier (scseqfm.metrics).

The harness is model-agnostic: it takes an "embedder" callable (X, adt) -> latent
and a "classifier" that fits on train latent + labels and predicts on test.

Usage:
    python scripts/run_evaluation.py --h5ad tests/golden/hao_subset_ci.h5ad \
        --label-col celltype.l1 --donor-col donor_id --out results/eval_subset.json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Callable, Optional

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from scseqfm.config import SEED  # noqa: E402
from scseqfm.splits import donor_split  # noqa: E402
from scseqfm.metrics import (  # noqa: E402
    macro_f1, rare_type_recall, expected_calibration_error, brier_score,
)


def _to_dense(X):
    return X.toarray() if hasattr(X, "toarray") else np.asarray(X)


def _encode_labels(y: np.ndarray) -> tuple[np.ndarray, list]:
    """Map arbitrary string labels to 0..K-1; return (codes, classes)."""
    classes = sorted(set(str(v) for v in y))
    idx = {c: i for i, c in enumerate(classes)}
    return np.array([idx[str(v)] for v in y]), classes


class LogRegClassifier:
    """Seeded logistic regression on a latent space (the scVI/totalVI baseline)."""

    def __init__(self, seed: int = SEED):
        self.seed = seed
        self._clf = None
        self._classes = None

    def fit(self, latent: np.ndarray, y: np.ndarray):
        from sklearn.linear_model import LogisticRegression
        y_codes, classes = _encode_labels(y)
        self._clf = LogisticRegression(max_iter=1000, random_state=self.seed)
        self._clf.fit(latent, y_codes)
        self._classes = classes
        return self

    def predict_proba(self, latent: np.ndarray) -> np.ndarray:
        return self._clf.predict_proba(latent)

    @property
    def classes(self):
        return self._classes


def evaluate_classifier(y_true: np.ndarray, y_prob: np.ndarray,
                       rare_max_support: int = 50, classes=None) -> dict:
    """Compute the metric set for one model on one split.

    ``classes`` is the classifier's sorted training-label list (``clf.classes``);
    ``y_prob``'s columns correspond to it in that order. Truth labels are encoded
    in that space so the truth codes align with the predicted-probability columns.
    Test-only labels (a cell type absent from ALL training donors — the model
    structurally cannot predict it, there is no output column for it) receive the
    sentinel code ``n_classes`` and are counted as guaranteed misses in every
    metric (macro-F1 F1=0, rare-type recall 0, ECE treats them as misclassified,
    Brier p_correct=0 → worst case). This is the project's abstention-as-error
    convention applied to evaluation (decision 2026-12-11).

    If ``classes`` is None the eval set is encoded in isolation (legacy path);
    that is only correct when the eval label set equals the training label set,
    so callers should always pass ``clf.classes``.
    """
    n_classes = y_prob.shape[1]
    if classes is None:
        y_true_codes, classes = _encode_labels(y_true)
    else:
        idx = {str(c): i for i, c in enumerate(classes)}
        # unknown-to-the-classifier labels -> sentinel n_classes (guaranteed miss)
        y_true_codes = np.array([idx.get(str(v), n_classes) for v in y_true],
                                dtype=int)
    # align predicted class order to truth class order
    pred_codes = y_prob.argmax(axis=1)
    macro = macro_f1(y_true_codes, pred_codes)
    rare = rare_type_recall(y_true_codes, pred_codes, max_support=rare_max_support)
    ece = expected_calibration_error(y_true_codes, y_prob)
    brier = brier_score(y_true_codes, y_prob)
    return {
        "macro_f1": round(float(macro), 4),
        "rare_type_recall": round(float(rare), 4),
        "ece": round(float(ece), 4),
        "brier": round(float(brier), 4),
        "n_classes": len(classes),
    }


def run_model(name: str, embedder: Callable, y_true: np.ndarray,
              donor_ids: np.ndarray, test_fraction: float = 0.2,
              n_seeds: int = 1) -> dict:
    """Run one model through donor-split evaluation; return metrics + timing.

    With ``n_seeds > 1``, averages macro_f1 / rare_type_recall / ece / brier over
    ``n_seeds`` donor-split seeds (project seed + offsets) and reports mean ± std.
    The latent space is model-derived and seed-independent per model, so we refit
    the split (and classifier) per seed but reuse the latent across seeds when the
    embedder is deterministic.
    """
    f1s, rares, eces, briers, runtimes = [], [], [], [], []
    n_train = n_test = tr_donors = te_donors = None
    for s in range(n_seeds):
        seed = SEED + s
        split = donor_split(donor_ids, test_fraction=test_fraction, seed=seed)
        train_idx = np.where(split.train)[0]
        test_idx = np.where(split.test)[0]

        t0 = time.time()
        latent = embedder()
        clf = LogRegClassifier(seed=seed)
        clf.fit(latent[train_idx], y_true[train_idx])
        y_prob = clf.predict_proba(latent[test_idx])
        runtimes.append(time.time() - t0)

        m = evaluate_classifier(y_true[test_idx], y_prob, classes=clf.classes)
        f1s.append(m["macro_f1"]); rares.append(m["rare_type_recall"])
        eces.append(m["ece"]); briers.append(m["brier"])
        n_train, n_test = int(split.n_train), int(split.n_test)
        tr_donors = int(len(set(donor_ids[split.train])))
        te_donors = int(len(set(donor_ids[split.test])))

    def _ms(vals):
        a = np.asarray(vals, dtype=float)
        return {"mean": round(float(a.mean()), 4),
                "std": round(float(a.std()), 4)} if len(a) > 1 else round(float(a[0]), 4)

    metrics = {
        "model": name,
        "macro_f1": _ms(f1s), "rare_type_recall": _ms(rares),
        "ece": _ms(eces), "brier": _ms(briers),
        "runtime_s": round(float(np.mean(runtimes)), 1),
        "n_seeds": n_seeds, "n_train": n_train, "n_test": n_test,
        "train_donors": tr_donors, "test_donors": te_donors,
    }
    return metrics


def load_h5ad_parts(path: Path) -> dict:
    """Load an h5ad and split combined X into RNA / ADT by var['modality']."""
    import anndata as ad
    a = ad.read_h5ad(path)
    mod = a.var["modality"].astype(str).to_numpy() if "modality" in a.var else None
    out = {"obs": a.obs, "var": a.var}
    if mod is not None:
        out["rna"] = _to_dense(a[:, mod == "rna"].X)
        out["adt"] = _to_dense(a[:, mod == "adt"].X)
        out["rna_names"] = list(a.var_names[mod == "rna"])
        out["adt_names"] = list(a.var_names[mod == "adt"])
    else:
        out["rna"] = _to_dense(a.X)
        out["adt"] = None
        out["rna_names"] = list(a.var_names)
        out["adt_names"] = []
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--h5ad", default=str(ROOT / "tests/golden/hao_subset_ci.h5ad"))
    ap.add_argument("--label-col", default="celltype.l1")
    ap.add_argument("--donor-col", default="donor_id")
    ap.add_argument("--out", default=str(ROOT / "results/eval_subset.json"))
    ap.add_argument("--test-fraction", type=float, default=0.2)
    ap.add_argument("--seeds", type=int, default=1,
                    help="number of donor-split seeds (project seed + offsets) for mean±std")
    ap.add_argument("--device", default="cpu",
                    help="torch device for the model rows ('cpu' default for "
                         "determinism; 'mps' on Apple Silicon)")
    args = ap.parse_args()

    parts = load_h5ad_parts(Path(args.h5ad))
    obs = parts["obs"]
    y_true = obs[args.label_col].astype(str).to_numpy()
    donor_ids = obs[args.donor_col].astype(str).to_numpy()
    print(f"loaded {args.h5ad}: {obs.shape[0]} cells, "
          f"{len(set(y_true))} label classes, {len(set(donor_ids))} donors")

    results = []

    # --- scVI (RNA-only) ---
    from scseqfm.models.vi import VIAdapter
    rna = parts["rna"]
    scvi_embed = lambda: VIAdapter(modality="rna", n_latent=10, seed=SEED,  # noqa: E731
                                   device=args.device).fit(rna).embed()
    results.append(run_model("scVI latent + LogReg", scvi_embed, y_true, donor_ids,
                             test_fraction=args.test_fraction, n_seeds=args.seeds))
    print("scVI:", results[-1])

    # --- totalVI (RNA+ADT) ---
    if parts["adt"] is not None:
        adt = parts["adt"]
        tvi_embed = lambda: VIAdapter(modality="multimodal", n_latent=10, seed=SEED,  # noqa: E731
                                      device=args.device).fit(rna, adt=adt).embed()
        results.append(run_model("totalVI latent + LogReg", tvi_embed, y_true, donor_ids,
                                 test_fraction=args.test_fraction, n_seeds=args.seeds))
        print("totalVI:", results[-1])

    # --- Geneformer V2 zero-shot embeddings (RNA-only foundation model) ---
    if importlib.util.find_spec("transformers") is not None:
        from scseqfm.models.geneformer import GeneformerAdapter
        gf_embed = lambda: GeneformerAdapter(device=args.device).fit(  # noqa: E731
            rna, var_names=parts["rna_names"]).embed()
        results.append(run_model("Geneformer V2 zero-shot + LogReg", gf_embed,
                                 y_true, donor_ids,
                                 test_fraction=args.test_fraction, n_seeds=args.seeds))
        print("Geneformer:", results[-1])
    else:
        print("Geneformer row skipped: transformers not installed")

    # --- our GMM gating (baseline) ---
    from scseqfm.gating import gate_panel, gate_l1_labels, PREFERRED_CLONES
    adt_names = parts["adt_names"]
    clone_set = {v.replace("_", "-").lower() for v in PREFERRED_CLONES.values()}
    adt_cols = [c for c in adt_names if c.replace("_", "-").lower() in clone_set]
    if adt_cols:
        col_idx = [adt_names.index(c) for c in adt_cols]
        X_adt_sub = parts["adt"][:, col_idx]
        import pandas as pd
        panel = gate_panel(pd.DataFrame(X_adt_sub, columns=adt_cols), markers=adt_cols)
        labels, _report = gate_l1_labels(panel)
        pred = labels.astype(str).to_numpy()
        # score gating as a "classifier": one-hot the predicted label, align to truth classes
        y_true_codes, classes = _encode_labels(y_true)
        pred_codes = np.array([classes.index(p) if p in classes else -1 for p in pred])
        # macro-F1 over truth classes (gating 'unassigned' -> not a truth class -> counts as miss)
        macro = macro_f1(y_true_codes, pred_codes)
        rare = rare_type_recall(y_true_codes, pred_codes)
        results.append({
            "model": "GMM gating (L1)", "macro_f1": round(float(macro), 4),
            "rare_type_recall": round(float(rare), 4),
            "n_test": int(len(pred)), "note": "no probability output; ECE/Brier N/A",
        })
        print("GMM gating:", results[-1])

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as fh:
        json.dump(results, fh, indent=2)
    print(f"\nwrote {len(results)} model rows to {out_path}")


if __name__ == "__main__":
    main()