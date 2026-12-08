"""Tests for scripts/verify_suspension.py helpers (URL naming, MT identification)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import verify_suspension as vs  # noqa: E402


class TestUrlFilename:
    def test_plain_url(self):
        url = "https://datasets.cellxgene.cziscience.com/d71de9ae-523a-452b-9578-d006da7fb487.h5ad"
        assert vs._url_filename(url) == "d71de9ae-523a-452b-9578-d006da7fb487.h5ad"

    def test_url_with_query(self):
        assert vs._url_filename("https://example.com/file.h5ad?token=abc") == "file.h5ad"

    def test_url_trailing_slash(self):
        assert vs._url_filename("https://example.com/dir/") == "dir"

    def test_url_no_filename(self):
        # bare domain: the domain itself is the last segment (valid filename)
        assert vs._url_filename("https://example.com/") == "example.com"

    def test_empty_string_falls_back(self):
        assert vs._url_filename("") == "download.h5ad"


class TestMtIdentification:
    def test_symbol_keyed(self):
        import anndata

        genes = ["CD3D", "MT-ND1", "MT-RNR2", "GAPDH"]
        ad = anndata.AnnData(np.zeros((2, len(genes))))
        ad.var_names = genes
        idx, syms, strategy = vs.identify_mt_genes(ad)
        assert strategy == "symbol-index"
        assert sorted(syms) == ["MT-ND1", "MT-RNR2"]
        assert idx.size == 2

    def test_ensembl_keyed(self):
        import anndata

        ens = ["ENSG00000198888", "ENSG00000210082", "ENSG00000000000"]
        ad = anndata.AnnData(np.zeros((2, len(ens))))
        ad.var_names = ens
        idx, syms, strategy = vs.identify_mt_genes(ad)
        assert strategy == "ensembl-index"
        assert idx.size == 2
        assert sorted(syms) == ["MT-ND1", "MT-RNR2"]

    def test_no_mt_genes(self):
        import anndata

        ad = anndata.AnnData(np.zeros((2, 3)))
        ad.var_names = ["A", "B", "C"]
        idx, syms, strategy = vs.identify_mt_genes(ad)
        assert strategy == "none"
        assert idx.size == 0


class TestAdtDetection:
    def test_no_false_positive_on_protein_coding(self):
        """The bug: substring-matching 'protein' caught 'protein_coding'
        (the biotype of nearly every gene), false-positiving ~19k genes."""
        import anndata

        n = 50
        ad = anndata.AnnData(np.zeros((4, n)))
        ad.var_names = [f"ENSG{i:011d}" for i in range(n)]
        ad.var["feature_biotype"] = ["protein_coding"] * n
        assert vs.find_adt_channels(ad) == []

    def test_real_antibody_biotype_detected(self):
        import anndata

        n = 10
        ad = anndata.AnnData(np.zeros((4, n)))
        ad.var_names = [f"ENSG{i:011d}" for i in range(n)]
        ad.var["feature_biotype"] = ["protein_coding"] * (n - 3) + ["antibody"] * 3
        assert len(vs.find_adt_channels(ad)) == 3

    def test_name_pattern_still_works(self):
        import anndata

        ad = anndata.AnnData(np.zeros((4, 5)))
        ad.var_names = ["CD3D", "CD19", "Rat-IgG1-1", "GAPDH", "ACTB"]
        found = vs.find_adt_channels(ad)
        assert set(found) == {"CD3D", "CD19", "Rat-IgG1-1"}


class TestMtRrnaReporting:
    def test_rrna_absence_flagged(self):
        import anndata

        genes = ["MT-ND1", "MT-ND2", "GAPDH"]  # no MT-RNR1/2
        ad = anndata.AnnData(np.zeros((2, len(genes))))
        ad.var_names = genes
        idx, syms, strategy = vs.identify_mt_genes(ad)
        assert sorted(set(vs.MT_RRNA) - set(syms)) == ["MT-RNR1", "MT-RNR2"]


class TestMtFraction:
    def test_fraction_computation(self):
        import anndata
        from scipy import sparse

        # 4 cells x 4 genes; MT genes are the last 2 columns
        X = np.array([
            [10, 0, 10, 10],   # MT fraction 20/30
            [0, 0, 0, 0],      # empty cell -> 0
            [0, 0, 5, 5],      # all-MT cell -> 1.0
            [1, 1, 1, 1],      # MT fraction 2/4
        ], dtype=float)
        ad = anndata.AnnData(X)
        ad.var_names = ["G1", "G2", "MT-A", "MT-B"]
        frac = vs.mt_fraction_per_cell(ad, np.array([2, 3]))
        np.testing.assert_allclose(frac, [20 / 30, 0.0, 1.0, 0.5])

    def test_fraction_sparse(self):
        import anndata
        from scipy import sparse

        X = sparse.csr_matrix(np.array([[1, 9], [9, 1]], dtype=float))
        ad = anndata.AnnData(X)
        ad.var_names = ["MT-A", "G1"]
        frac = vs.mt_fraction_per_cell(ad, np.array([0]))
        # row 0: MT=1 of 10 -> 0.1 ; row 1: MT=9 of 10 -> 0.9
        np.testing.assert_allclose(frac, [0.1, 0.9])