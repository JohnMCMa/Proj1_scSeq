"""Tests for gene-identifier harmonization (hg19/GRCh38 -> Ensembl)."""

from __future__ import annotations

import numpy as np
import pytest

from scseqfm.harmonize import (
    GeneMapping,
    harmonize_matrix,
    shared_gene_space,
    marker_report,
    KEY_MARKERS,
)


class TestGeneMapping:
    def test_load_from_table(self, gene_mapping: GeneMapping):
        assert gene_mapping.resolve("CD3D") == "ENSG00000167286"
        assert gene_mapping.resolve("cd3d") == "ENSG00000167286"  # case-insensitive
        assert gene_mapping.resolve("NOT_A_GENE") is None

    def test_resolve_many(self, gene_mapping: GeneMapping):
        out = gene_mapping.resolve_many(["CD3D", "CD4", "FAKE"])
        assert out["CD3D"] == "ENSG00000167286"
        assert out["FAKE"] is None

    def test_n_symbols(self, gene_mapping: GeneMapping):
        assert gene_mapping.n_symbols == 8


class TestHarmonizeMatrix:
    def test_symbol_to_ensembl(self, input_counts, gene_mapping: GeneMapping):
        mat = input_counts.to_numpy()
        genes = list(input_counts.columns)
        out, unmapped = harmonize_matrix(mat, genes, gene_mapping, id_type="symbol")
        # all 8 genes are in the mapping -> no unmapped
        assert len(unmapped) == 0
        assert out.shape == input_counts.shape

    def test_unmapped_genes_dropped(self, gene_mapping: GeneMapping):
        mat = np.array([[1, 2, 3]], dtype=float)
        genes = ["CD3D", "FAKE_GENE", "CD4"]
        out, unmapped = harmonize_matrix(mat, genes, gene_mapping, id_type="symbol")
        assert len(unmapped) == 1
        assert out.shape[1] == 2  # FAKE_GENE dropped

    def test_duplicate_ensembl_collapsed(self, gene_mapping: GeneMapping):
        """Two symbols mapping to the same Ensembl ID should be summed."""
        # create a mapping where two symbols -> same ensembl
        m = GeneMapping.from_dict({"A": "ENSG0000001", "B": "ENSG0000001"})
        mat = np.array([[1, 2]], dtype=float)
        out, _ = harmonize_matrix(mat, ["A", "B"], m, id_type="symbol")
        assert out.shape[1] == 1
        assert out.iloc[0, 0] == 3.0


class TestSharedGeneSpace:
    def test_strict_intersection(self, gene_mapping: GeneMapping):
        # two datasets sharing some genes; ONLY1/ONLY2 are unmapped aliases
        m1 = np.zeros((2, 4))
        m2 = np.zeros((2, 4))
        g1 = ["CD3D", "CD4", "CD19", "ONLY1"]
        g2 = ["CD3D", "CD4", "CD8A", "ONLY2"]
        shared, counts = shared_gene_space([m1, m2], [g1, g2], gene_mapping)
        # shared space is in Ensembl-ID space (the canonical coordinate system)
        assert gene_mapping.resolve("CD3D") in shared
        assert gene_mapping.resolve("CD4") in shared
        # unmapped aliases never enter the shared space
        assert "ONLY1" not in shared
        assert "ONLY2" not in shared

    def test_min_datasets_threshold(self, gene_mapping: GeneMapping):
        m1 = np.zeros((2, 3))
        m2 = np.zeros((2, 3))
        m3 = np.zeros((2, 3))
        g1 = ["CD3D", "CD4", "X"]
        g2 = ["CD3D", "CD8A", "Y"]
        g3 = ["CD3D", "Z"]
        shared, counts = shared_gene_space(
            [m1, m2, m3], [g1, g2, g3], gene_mapping, min_datasets=2
        )
        # CD3D is in all 3 datasets; CD4/CD8A appear in only 1 each; X/Y/Z unmapped
        assert gene_mapping.resolve("CD3D") in shared
        assert len(shared) == 1  # only CD3D qualifies at >=2 datasets


class TestMarkerReport:
    def test_all_markers_present(self, gene_mapping: GeneMapping):
        # shared space = all mapped ensembl IDs
        all_ens = list(gene_mapping.ensembl_to_symbol.keys())
        report = marker_report(all_ens, gene_mapping)
        # all key markers that are in the mapping should be present
        assert "CD3D" in report["present"]
        assert "CD4" in report["present"]
        # markers not in the mapping (e.g. FOXP3) should be absent
        assert "FOXP3" in report["absent"]

    def test_missing_marker_reported(self, gene_mapping: GeneMapping):
        # only provide a subset of ensembl IDs
        subset = [gene_mapping.resolve("CD3D"), gene_mapping.resolve("CD4")]
        report = marker_report(subset, gene_mapping)
        assert "CD3D" in report["present"]
        assert "CD4" in report["present"]
        assert "CD19" in report["absent"]