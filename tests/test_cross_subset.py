"""Tests against the committed cross-corpus golden fixtures.

``tests/golden/cellxgene_eryilmaz_subset_ci.h5ad`` and
``cellxgene_indonesia_subset_ci.h5ad`` are ~2,000-cell subsets of the curated
Eryilmaz 2026 / Fachrul Indonesia h5ads, selected by
``scripts/make_golden_subset.py --build cross`` (seed 20200208), stratified by
the curated label map's project-L1 targets, ALL genes kept (the corpus-full
gene space of the transfer plan's G3 references). These tests are the CI
regression baseline for the R11/R12 eval targets: structure, the label-map
round trip, and the selection-record agreement. Everything runs in the 3.9
test venv — the fixtures and the curated maps are committed, so CI needs no
``data/curated/`` access.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scseqfm.label_maps import PROJECT_L1, label_map_for_dataset, map_labels

GOLDEN = Path(__file__).resolve().parent / "golden"

ERY = "cellxgene_eryilmaz_vaccine_pbmc"
IND = "cellxgene_indonesia_pbmc"

# Stable curation facts pinned against the fixtures (verified 2026-12-10):
# corpus-full gene counts, and which project-L1 classes each corpus's source
# vocabulary reaches (Indonesia has no `other T` source class).
EXPECTED = {
    ERY: {
        "h5ad": GOLDEN / "cellxgene_eryilmaz_subset_ci.h5ad",
        "csv": GOLDEN / "cellxgene_eryilmaz_selection.csv",
        "n_vars": 35476,
        "n_donors_exact": 15,
        "l1_classes": {"Mono", "CD4 T", "CD8 T", "DC", "NK", "B", "other T", "other"},
    },
    IND: {
        "h5ad": GOLDEN / "cellxgene_indonesia_subset_ci.h5ad",
        "csv": GOLDEN / "cellxgene_indonesia_selection.csv",
        "n_vars": 36030,
        "n_donors_exact": None,  # 199 donors in the source; floor below
        "n_donors_min": 50,
        "l1_classes": {"Mono", "CD4 T", "CD8 T", "DC", "NK", "B", "other"},
    },
}

EXPECTED_OBS_COLS = ["donor_id", "celltype.l1", "source_cell_type"]
EXPECTED_VAR_COLS = ["feature_name", "feature_reference", "feature_biotype", "feature_type"]
MIN_PER_CLASS = 100  # conservative degeneration floor (measured mins: 123 / 182)


@pytest.fixture(scope="module", params=sorted(EXPECTED))
def dataset(request):
    spec = EXPECTED[request.param]
    import anndata as ad

    assert spec["h5ad"].exists(), f"run scripts/make_golden_subset.py --build cross ({spec['h5ad']})"
    adata = ad.read_h5ad(spec["h5ad"])
    selection = pd.read_csv(spec["csv"])
    return {"name": request.param, "adata": adata, "selection": selection, **spec}


class TestStructure:
    def test_shape(self, dataset):
        assert dataset["adata"].n_obs == 2000

    def test_gene_space_is_corpus_full(self, dataset):
        assert dataset["adata"].n_vars == dataset["n_vars"]
        assert len(set(dataset["adata"].var_names)) == dataset["adata"].n_vars  # unique
        # Ensembl-keyed per the CELLxGENE schema
        assert dataset["adata"].var_names.astype(str).str.match(r"^ENSG").mean() >= 0.95

    def test_var_whitelist(self, dataset):
        assert list(dataset["adata"].var.columns) == EXPECTED_VAR_COLS

    def test_obs_whitelist(self, dataset):
        assert list(dataset["adata"].obs.columns) == EXPECTED_OBS_COLS

    def test_x_is_raw_integer_counts(self, dataset):
        X = dataset["adata"].X
        data = X.data if hasattr(X, "data") else X
        assert np.all(data == np.round(data)), "X is not integer-valued — not raw counts"
        assert np.all(data >= 0)

    def test_all_expected_l1_classes_present(self, dataset):
        l1 = dataset["adata"].obs["celltype.l1"].astype(str)
        assert set(l1.unique()) == dataset["l1_classes"]

    def test_no_class_is_degenerate(self, dataset):
        vc = dataset["adata"].obs["celltype.l1"].astype(str).value_counts()
        for cls in dataset["l1_classes"]:
            assert vc.get(cls, 0) >= MIN_PER_CLASS, f"{cls}: {vc.get(cls, 0)} < {MIN_PER_CLASS}"

    def test_donor_coverage(self, dataset):
        n = dataset["adata"].obs["donor_id"].astype(str).nunique()
        if dataset.get("n_donors_exact") is not None:
            assert n == dataset["n_donors_exact"]
        else:
            assert n >= dataset["n_donors_min"], f"only {n} donors in the fixture"


class TestLabelMapRoundTrip:
    def test_map_applied_to_source_column_reproduces_fixture_labels(self, dataset):
        adata = dataset["adata"]
        lm = label_map_for_dataset(dataset["name"])
        mapped = map_labels(adata.obs["source_cell_type"].to_numpy(), lm)
        np.testing.assert_array_equal(mapped, adata.obs["celltype.l1"].astype(str).to_numpy())

    def test_labels_within_project_vocabulary(self, dataset):
        l1 = dataset["adata"].obs["celltype.l1"].astype(str)
        assert set(l1.unique()) <= set(PROJECT_L1)


class TestSelectionRecord:
    def test_selection_matches_fixture(self, dataset):
        adata, sel = dataset["adata"], dataset["selection"]
        assert len(sel) == adata.n_obs
        assert set(sel["barcode"].astype(str)) == set(adata.obs_names.astype(str))
        # per-cell agreement for the stratum columns (rows are barcodes)
        got = adata.obs.loc[sel["barcode"].astype(str)]
        pd.testing.assert_series_equal(
            got["donor_id"].astype(str).reset_index(drop=True),
            sel["donor_id"].astype(str).reset_index(drop=True),
        )
        pd.testing.assert_series_equal(
            got["celltype.l1"].astype(str).reset_index(drop=True),
            sel["celltype_l1"].astype(str).reset_index(drop=True),
            check_names=False,  # obs column `celltype.l1` vs record column `celltype_l1`
        )
