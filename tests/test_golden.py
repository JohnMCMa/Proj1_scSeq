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
    """End-to-end pipeline must reproduce the committed golden outputs."""

    def test_embedding_checksum_matches(self, golden_dir: Path, expected_summary: dict):
        """The embedding checksum in summary.json must match the committed value."""
        out = golden_dir / "expected"
        summary = run_pipeline(golden_dir / "input_counts.csv", out, n_components=3)
        assert summary["embedding_checksum"] == expected_summary["embedding_checksum"]

    def test_normalized_checksum_matches(self, golden_dir: Path, expected_summary: dict):
        out = golden_dir / "expected"
        summary = run_pipeline(golden_dir / "input_counts.csv", out, n_components=3)
        assert summary["normalized_checksum"] == expected_summary["normalized_checksum"]

    def test_embedding_shape(self, golden_dir: Path, input_counts):
        out = golden_dir / "expected"
        run_pipeline(golden_dir / "input_counts.csv", out, n_components=3)
        emb = np.load(out / "embedding.npy")
        assert emb.shape == (input_counts.shape[0], 3)

    def test_embedding_tsv_matches_npy(self, golden_dir: Path):
        """The human-readable TSV must agree with the binary NPY."""
        out = golden_dir / "expected"
        run_pipeline(golden_dir / "input_counts.csv", out, n_components=3)
        npy = np.load(out / "embedding.npy")
        tsv = np.loadtxt(out / "embedding.tsv")
        np.testing.assert_allclose(tsv, npy, atol=1e-9)

    def test_summary_json_is_valid(self, golden_dir: Path):
        out = golden_dir / "expected"
        run_pipeline(golden_dir / "input_counts.csv", out, n_components=3)
        with (out / "summary.json").open() as fh:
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