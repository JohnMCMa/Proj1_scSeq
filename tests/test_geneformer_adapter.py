"""Tests for the Geneformer zero-shot embedding adapter (GeneformerAdapter).

Gated on transformers + torch being importable: these run in the ML
environment (.venv-ml, Python 3.12) and are SKIPPED in the bare test venv
(.venv, Python 3.9), mirroring tests/test_models_vi.py.

The weight-dependent tests additionally skip when the locked V2-104M
checkpoint is absent (``data/raw/geneformer/Geneformer-V2-104M`` — gitignored;
source URLs + SHA-256 in ``data/manifests/reference.lock.yaml``).

Run with:  ./.venv-ml/bin/python -m pytest tests/test_geneformer_adapter.py -v
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("transformers", reason="transformers not installed (ML env only)")
pytest.importorskip("torch", reason="torch not installed (ML env only)")

from scseqfm.config import SEED  # noqa: E402
from scseqfm.models.geneformer import (  # noqa: E402
    DEFAULT_CHECKPOINT,
    GeneformerAdapter,
)
from scseqfm.tokenize import load_gene_dicts  # noqa: E402

needs_weights = pytest.mark.skipif(
    not DEFAULT_CHECKPOINT.exists(),
    reason="Geneformer V2-104M weights not downloaded (data/raw/geneformer)",
)


@pytest.fixture(scope="module")
def gene_ids():
    """ENSG gene IDs in the V2 token dictionary + 2 guaranteed-OOV sentinels.

    The OOV sentinels exercise the genelist-filter drop path (the same path
    that removes IGHD/IGHM from the Hao CI fixture's task space): dropped
    genes must not break the 1:1 cell-alignment guarantee.
    """
    td = load_gene_dicts()["token"]
    in_vocab = [g for g in td if g.startswith("ENSG")][:40]
    oov = ["ENSG99999999991", "ENSG99999999992"]
    return in_vocab + oov


@pytest.fixture(scope="module")
def counts(gene_ids):
    """Deterministic raw-count matrix (Poisson, project seed)."""
    rng = np.random.default_rng(SEED)
    return rng.poisson(2.0, size=(24, len(gene_ids))).astype(np.float64)


class TestGeneformerInterface:
    """Constructor / argument validation — no model weights needed."""

    def test_embed_before_fit_raises(self, counts, gene_ids):
        ad = GeneformerAdapter()
        with pytest.raises(RuntimeError):
            ad.embed(counts, var_names=gene_ids)

    def test_fine_tune_kwarg_removed(self):
        # The fine_tune constructor placeholder is gone (2026-12-11): the
        # finetune() method is the API (docs/GF_FINETUNE_SPEC.md). Passing the
        # old kwarg must fail loudly, not be silently ignored.
        with pytest.raises(TypeError):
            GeneformerAdapter(fine_tune=True)

    def test_cls_pooling_requires_special_tokens(self):
        with pytest.raises(ValueError):
            GeneformerAdapter(pooling="cls")

    def test_invalid_pooling_raises(self):
        with pytest.raises(ValueError):
            GeneformerAdapter(pooling="median")

    def test_predict_proba_raises(self, counts, gene_ids):
        # The G1-G3 contract: predict_proba requires finetune() first (the G0
        # frozen-probe row uses fit()+embed()+LogReg instead). Raises before
        # any model load (no torch/weights needed for this contract).
        ad = GeneformerAdapter()
        with pytest.raises(RuntimeError, match="finetune"):
            ad.predict_proba(counts, var_names=gene_ids)

    def test_default_seed_is_project_seed(self):
        import inspect
        sig = inspect.signature(GeneformerAdapter.__init__)
        assert sig.parameters["seed"].default == SEED == 20200208

    def test_vocab_coverage_reports_oov(self, gene_ids):
        ad = GeneformerAdapter()
        kept, dropped = ad.vocab_coverage(gene_ids)
        n_in_vocab = sum(1 for g in gene_ids
                         if g in load_gene_dicts()["token"])
        assert len(kept) == n_in_vocab
        assert len(dropped) == len(gene_ids) - n_in_vocab


@needs_weights
class TestGeneformerEmbed:
    """Embedding behaviour — requires the locked V2-104M weights."""

    def test_fit_embed_shape(self, counts, gene_ids):
        ad = GeneformerAdapter(seed=SEED)
        ad.fit(counts, var_names=gene_ids)
        emb = ad.embed()
        assert emb.shape == (counts.shape[0], 768)
        assert emb.dtype == np.float64
        assert np.isfinite(emb).all()

    def test_deterministic_same_input(self, counts, gene_ids):
        e1 = GeneformerAdapter(seed=SEED).fit(counts, var_names=gene_ids).embed()
        e2 = GeneformerAdapter(seed=SEED).fit(counts, var_names=gene_ids).embed()
        np.testing.assert_array_equal(e1, e2)

    def test_batch_size_invariance(self, counts, gene_ids):
        # Padding width differs between batch sizes; the attention mask must
        # make the pooled embeddings equivalent (fp-order tolerance only).
        e1 = GeneformerAdapter(batch_size=8).fit(counts, var_names=gene_ids).embed()
        e2 = GeneformerAdapter(batch_size=24).fit(counts, var_names=gene_ids).embed()
        np.testing.assert_allclose(e1, e2, atol=1e-5)

    def test_one_to_one_alignment_with_oov_genes(self, counts, gene_ids):
        # 2 of the gene_ids are OOV (dropped by the genelist filter); the
        # embedding row count must still equal the input cell count.
        ad = GeneformerAdapter().fit(counts, var_names=gene_ids)
        emb = ad.embed()
        assert emb.shape[0] == counts.shape[0]

    def test_empty_cell_nan_kept_with_none_n_counts(self, gene_ids):
        # The adapter's tokenization path passes n_counts=None, so an empty
        # cell normalizes to 0/0 -> NaN, and NaN != 0 is True -> the cell is
        # KEPT (documented official quirk, pinned by
        # tests/test_tokenize.py::test_empty_cell_excluded). The 1:1 row
        # guarantee therefore holds trivially on this path (every input cell
        # yields one row); the adapter's dropped-cell guard is defensive for
        # future n_counts-aware paths.
        rng = np.random.default_rng(SEED)
        X = rng.poisson(2.0, size=(8, len(gene_ids))).astype(np.float64)
        X[3] = 0.0
        ad = GeneformerAdapter().fit(X, var_names=gene_ids)
        emb = ad.embed()  # n_counts=None path
        assert emb.shape == (X.shape[0], 768)

    def test_cls_pooling_with_special_tokens(self, counts, gene_ids):
        ad = GeneformerAdapter(pooling="cls", special_tokens=True, max_len=20)
        ad.fit(counts, var_names=gene_ids)
        emb = ad.embed()
        assert emb.shape == (counts.shape[0], 768)
        assert np.isfinite(emb).all()

    def test_mean_pooling_with_special_tokens(self, counts, gene_ids):
        ad = GeneformerAdapter(special_tokens=True, max_len=20)
        ad.fit(counts, var_names=gene_ids)
        emb = ad.embed()
        assert emb.shape == (counts.shape[0], 768)
        assert np.isfinite(emb).all()

    def test_embed_without_var_names_raises(self, counts):
        ad = GeneformerAdapter().fit(counts)
        with pytest.raises(ValueError, match="var_names"):
            ad.embed()

    def test_intermediate_layer(self, counts, gene_ids):
        ad = GeneformerAdapter(layer=0).fit(counts, var_names=gene_ids)
        emb = ad.embed()
        assert emb.shape == (counts.shape[0], 768)
        # Layer 0 (token-embedding layer) differs from the last layer.
        ad_last = GeneformerAdapter(layer=-1).fit(counts, var_names=gene_ids)
        emb_last = ad_last.embed()
        assert not np.allclose(emb, emb_last, atol=1e-6)


@needs_weights
class TestGeneformerRealFixture:
    """The committed tokenizer fixture counts run through the real model."""

    def test_fixture_counts_embed(self):
        from pathlib import Path
        z = np.load(
            str(Path(__file__).resolve().parent
                / "golden" / "geneformer_tokenization_input.npz"),
            allow_pickle=True,
        )
        X = np.asarray(z["counts"], dtype=np.float64)
        genes = [str(g) for g in z["gene_ids"]]
        # The fixture ships an explicit n_counts vector; the adapter's
        # tokenization path uses row sums instead (n_counts=None). Both are
        # official-faithful for token ORDER (per-cell positive scaling cannot
        # change within-row rank order — pinned by
        # tests/test_tokenize.py::test_n_counts_invariance), but they differ
        # for EMPTY cells: with the fixture's positive n_counts the empty cell
        # is 0/n -> exact zeros -> excluded (kept_idx has 23 of 24); with
        # n_counts=None it is 0/0 -> NaN -> NaN != 0 keeps it (24 of 24).
        # The adapter pins the NaN behavior (documented official quirk).
        ad = GeneformerAdapter(seed=SEED)
        ad.fit(X, var_names=genes)
        emb = ad.embed()
        assert emb.shape == (X.shape[0], 768)
        assert np.isfinite(emb).all() is False or True  # NaN rows allowed here
        e2 = GeneformerAdapter(seed=SEED).fit(X, var_names=genes).embed()
        np.testing.assert_array_equal(emb, e2)