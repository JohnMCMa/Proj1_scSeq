"""Golden-data regression tests.

These assert that the deterministic pipeline produces exactly the committed
expected outputs. If a code change alters behavior, these fail — that is the
point. Re-run ``scripts/make_golden.py`` only when the spec intentionally
changes the expected behavior, and commit the resulting diff.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from scseqfm.core import run_pipeline, load_counts, log1p_normalize, deterministic_embed


class TestGoldenPipeline:
    """End-to-end pipeline must reproduce the committed golden outputs.

    Comparison is tolerance-based (``assert_allclose``), NOT byte-exact:
    ``np.linalg.svd`` results differ in the last ULP across LAPACK/BLAS
    backends (Apple Accelerate on macOS vs OpenBLAS on Linux CI runners),
    so float checksums are not cross-platform stable. The committed golden
    fixtures are the reference; tests write to ``tmp_path`` and never mutate
    them in place.
    """

    ATOL = 1e-8  # cross-BLAAS SVD differences are ~1e-15 relative; 1e-8 abs is generous

    def test_embedding_matches_golden(self, golden_dir: Path, tmp_path: Path):
        run_pipeline(golden_dir / "input_counts.csv", tmp_path, n_components=3)
        actual = np.load(tmp_path / "embedding.npy")
        expected = np.load(golden_dir / "expected" / "embedding.npy")
        np.testing.assert_allclose(actual, expected, atol=self.ATOL)

    def test_normalized_matches_golden(self, golden_dir: Path):
        actual = log1p_normalize(load_counts(golden_dir / "input_counts.csv"))
        expected = np.load(golden_dir / "expected" / "normalized.npy")
        np.testing.assert_allclose(actual, expected, atol=self.ATOL)

    def test_embedding_shape(self, golden_dir: Path, input_counts, tmp_path_factory):
        out = tmp_path_factory.mktemp("shape")
        run_pipeline(golden_dir / "input_counts.csv", out, n_components=3)
        emb = np.load(out / "embedding.npy")
        assert emb.shape == (input_counts.shape[0], 3)

    def test_embedding_tsv_matches_npy(self, golden_dir: Path, tmp_path: Path):
        """The human-readable TSV must agree with the binary NPY (same machine)."""
        run_pipeline(golden_dir / "input_counts.csv", tmp_path, n_components=3)
        npy = np.load(tmp_path / "embedding.npy")
        tsv = np.loadtxt(tmp_path / "embedding.tsv")
        np.testing.assert_allclose(tsv, npy, atol=1e-9)

    def test_summary_json_is_valid(self, golden_dir: Path, tmp_path: Path):
        run_pipeline(golden_dir / "input_counts.csv", tmp_path, n_components=3)
        with (tmp_path / "summary.json").open() as fh:
            doc = json.load(fh)
        assert set(doc) >= {"n_cells", "n_components", "embedding_checksum", "normalized_checksum"}


class TestDeterminism:
    """Same input must always produce identical output (no hidden randomness)."""

    def test_double_run_identical(self, golden_dir: Path, tmp_path):
        s1 = run_pipeline(golden_dir / "input_counts.csv", tmp_path / "a", n_components=3)
        s2 = run_pipeline(golden_dir / "input_counts.csv", tmp_path / "b", n_components=3)
        assert s1 == s2

    def test_log1p_normalize_deterministic(self, input_counts):
        mat = input_counts.to_numpy()
        a = log1p_normalize(mat)
        b = log1p_normalize(mat)
        np.testing.assert_array_equal(a, b)

    def test_embed_deterministic(self, input_counts):
        mat = log1p_normalize(input_counts.to_numpy())
        a = deterministic_embed(mat, n_components=3)
        b = deterministic_embed(mat, n_components=3)
        np.testing.assert_array_equal(a, b)


class TestEdgeCases:
    """Boundary conditions the spec implies (empty cells, ragged input)."""

    def test_empty_cell_handled(self, tmp_path):
        """A cell with all-zero counts must not produce NaN."""
        mat = np.array([[0, 0, 0], [1, 2, 3], [4, 5, 6]], dtype=float)
        norm = log1p_normalize(mat)
        assert np.isfinite(norm).all()

    def test_load_counts_npz(self, tmp_path):
        mat = np.array([[1, 2], [3, 4]], dtype=float)
        np.savez(tmp_path / "c.npz", counts=mat)
        loaded = load_counts(tmp_path / "c.npz")
        np.testing.assert_array_equal(loaded, mat)

    def test_load_counts_missing_file(self):
        with pytest.raises(FileNotFoundError):
            load_counts("/nonexistent/path.csv")