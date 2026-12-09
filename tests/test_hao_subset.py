"""Tests against the committed real-data golden subset (tests/golden/hao_subset_ci.h5ad).

The subset is ~2,000 cells selected from the Hao et al. 2021 multimodal PBMC
reference, stratified by the AUTHOR's celltype.l1 x donor_id with rare classes
oversampled (scripts/make_golden_subset.py, seed 20200208). These tests check
the subset's structure and that the gating/L1 pipeline runs on real data and
agrees with the author labels above a conservative floor.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# GMM fitting on near-constant real ADT channels emits benign sklearn k-means
# RuntimeWarnings (divide-by-zero / overflow in matmul); suppress for test noise.
warnings.filterwarnings("ignore", category=RuntimeWarning)

from scseqfm.gating import gate_panel, gate_l1_labels, PREFERRED_CLONES
from scseqfm.metrics import macro_f1
from scseqfm.splits import donor_split

GOLDEN = Path(__file__).resolve().parent / "golden"
CI_SUBSET = GOLDEN / "hao_subset_ci.h5ad"
SELECTION = GOLDEN / "hao_subset_selection.csv"

# Conservative regression floor: measured agreement (our L1 vs author l1) was
# 0.457 on 2026-12-09. The floor catches gross regressions, not scientific
# claims; raise it deliberately if agreement improves.
MACRO_F1_FLOOR = 0.40


@pytest.fixture(scope="module")
def subset():
    import anndata as ad
    return ad.read_h5ad(CI_SUBSET)


@pytest.fixture(scope="module")
def selection():
    return pd.read_csv(SELECTION)


class TestSubsetStructure:
    def test_exists(self):
        assert CI_SUBSET.exists(), "run scripts/make_golden_subset.py"

    def test_shape(self, subset):
        assert 1500 <= subset.n_obs <= 3000
        # 228 ADT channels + antibody-target RNA genes
        assert subset.n_vars > 228

    def test_modality_markers(self, subset):
        assert "modality" in subset.var
        vc = subset.var["modality"].astype(str).value_counts()
        assert vc.get("adt", 0) == 228
        assert vc.get("rna", 0) > 0

    def test_all_l1_classes_present(self, subset):
        l1 = subset.obs["celltype.l1"].astype(str)
        assert set(l1.unique()) >= {"CD4 T", "CD8 T", "NK", "B", "Mono", "DC", "other T", "other"}

    def test_all_donors_present(self, subset):
        donors = subset.obs["donor_id"].astype(str)
        assert set(donors.unique()) >= {f"P{i}" for i in range(1, 9)}

    def test_rare_classes_oversampled(self, subset):
        """Rare classes (DC, other T, other) have >= 100 cells each."""
        l1 = subset.obs["celltype.l1"].astype(str)
        vc = l1.value_counts()
        for cls in ("DC", "other T", "other"):
            assert vc.get(cls, 0) >= 100, f"{cls} under-represented: {vc.get(cls, 0)}"

    def test_selection_csv_matches(self, subset, selection):
        assert len(selection) == subset.n_obs
        assert set(selection["barcode"].astype(str)) == set(subset.obs_names.astype(str))

    def test_preferred_clones_present(self, subset):
        names = {str(v).replace("_", "-").lower() for v in subset.var_names}
        for clone in set(PREFERRED_CLONES.values()):
            assert clone.replace("_", "-").lower() in names, f"{clone} missing from fixture"


class TestGatingOnRealData:
    def test_gate_runs_and_no_call_path_exercised(self, subset):
        adt_cols = [str(c) for c in subset.var_names
                    if str(c).replace("_", "-").lower() in
                    {v.replace("_", "-").lower() for v in PREFERRED_CLONES.values()}]
        X = subset[:, adt_cols].X
        X = X.toarray() if hasattr(X, "toarray") else np.asarray(X)
        panel = gate_panel(pd.DataFrame(X, columns=adt_cols), markers=adt_cols)
        # the symmetric 90% rule must produce some no-calls on real data
        assert panel.isna().any().any(), "expected no-call cells on real ADT data"

    def test_l1_assignment_agrees_with_author_labels(self, subset):
        adt_cols = [str(c) for c in subset.var_names
                    if str(c).replace("_", "-").lower() in
                    {v.replace("_", "-").lower() for v in PREFERRED_CLONES.values()}]
        X = subset[:, adt_cols].X
        X = X.toarray() if hasattr(X, "toarray") else np.asarray(X)
        panel = gate_panel(pd.DataFrame(X, columns=adt_cols), markers=adt_cols)
        labels, report = gate_l1_labels(panel)
        mapping = {"CD4 T": "CD4 T", "CD8 T": "CD8 T", "NK": "NK", "B": "B",
                   "Mono": "Mono", "DC": "DC", "other T": "other T"}
        pred = labels.astype(str).map(mapping).fillna("unassigned")
        f1 = macro_f1(subset.obs["celltype.l1"].astype(str).to_numpy(),
                      pred.to_numpy())
        assert f1 >= MACRO_F1_FLOOR, f"macro-F1 {f1:.3f} below floor {MACRO_F1_FLOOR}"
        # accounting: every cell is assigned or unassigned
        assert sum(report["assigned"].values()) + report["unassigned"] == subset.n_obs

    def test_gating_deterministic(self, subset):
        adt_cols = [str(c) for c in subset.var_names
                    if str(c).replace("_", "-").lower() in
                    {v.replace("_", "-").lower() for v in PREFERRED_CLONES.values()}]
        X = subset[:, adt_cols].X
        X = X.toarray() if hasattr(X, "toarray") else np.asarray(X)
        df = pd.DataFrame(X, columns=adt_cols)
        p1 = gate_panel(df, markers=adt_cols)
        p2 = gate_panel(df, markers=adt_cols)
        pd.testing.assert_frame_equal(p1, p2)


class TestSplitsOnRealData:
    def test_donor_split_no_leakage(self, subset):
        donors = subset.obs["donor_id"].astype(str).to_numpy()
        split = donor_split(donors)
        train_donors = set(donors[split.train])
        test_donors = set(donors[split.test])
        assert train_donors.isdisjoint(test_donors)
        assert split.n_train + split.n_test == len(donors)