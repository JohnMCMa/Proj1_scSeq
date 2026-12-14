"""Tests for the scGPT zero-shot embedding adapter (``ScGPTAdapter``).

Gated on torch + scgpt being importable: these run in the scGPT environment
(``.venv-scgpt``, Python 3.12) and are SKIPPED in the bare test venv
(``.venv``, Python 3.9), mirroring tests/test_geneformer_adapter.py.

The weight-dependent tests additionally skip when the locked whole-human
checkpoint is absent (``data/raw/scgpt/whole-human`` — gitignored; source
URLs + SHA-256 in ``data/manifests/reference.lock.yaml``).

The symbol-map fixture test (:class:`TestSymbolMapFixture`) runs in BOTH
environments (pure JSON + anndata): it pins the ENSG->symbol mapping that
lets the golden CI fixture's Ensembl-keyed RNA matrix feed the
symbol-keyed scGPT vocabulary (191/191 coverage, no collisions, Hao-2021
identifiers preserved).

Run with:  ./.venv-scgpt/bin/python -m pytest tests/test_scgpt_adapter.py -v
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from scseqfm.config import SEED

# Interface tests (constructor validation) need no weights: run anywhere.
from scseqfm.models.scgpt import DEFAULT_CHECKPOINT, ScGPTAdapter  # noqa: E402

HAS_STACK = True
try:
    import torch  # noqa: F401
    import scgpt  # noqa: F401
except ImportError:  # pragma: no cover - bare test venv
    HAS_STACK = False

needs_weights = pytest.mark.skipif(
    not DEFAULT_CHECKPOINT.exists(),
    reason="scGPT whole-human checkpoint not downloaded "
           "(data/raw/scgpt/whole-human)",
)
needs_stack = pytest.mark.skipif(
    not HAS_STACK,
    reason="torch + scgpt not installed (ML env only)",
)

SYMBOL_MAP = "tests/golden/scgpt_task_space_symbols.json"


@pytest.fixture(scope="module")
def symbol_map():
    """The committed ENSG->symbol task-space mapping (pure JSON)."""
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    with open(root / SYMBOL_MAP) as fh:
        return json.load(fh)


@pytest.fixture(scope="module")
def counts(symbol_map):
    """Deterministic raw-count matrix over the task-space genes (Poisson,
    project seed) — same convention as the Geneformer tests. ``genes`` are
    gene SYMBOLS (the scGPT vocabulary is symbol-keyed), mapped from the
    fixture's ENSG keys."""
    rng = np.random.default_rng(SEED)
    genes = sorted(set(symbol_map.values()))
    return rng.poisson(2.0, size=(24, len(genes))).astype(np.float64), genes


class TestSymbolMapFixture:
    """The ENSG->symbol mapping fixture — runs in every environment."""

    def test_covers_golden_fixture_rna_genes(self, symbol_map):
        """Every RNA gene of the golden CI fixture maps to a symbol."""
        import anndata as ad
        from pathlib import Path

        root = Path(__file__).resolve().parents[1]
        a = ad.read_h5ad(str(root / "tests/golden/hao_subset_ci.h5ad"),
                         backed="r")
        try:
            rna = a.var["modality"].astype(str) == "rna"
            ensG = [str(g) for g in a.var_names[rna.to_numpy()]]
        finally:
            a.file.close()
        missing = [g for g in ensG if g not in symbol_map]
        assert not missing, f"{len(missing)} RNA genes unmapped: {missing[:5]}"
        assert len(ensG) == 191  # the task space (AGENTS.md "Do not re-derive")

    def test_values_are_symbols_without_collisions(self, symbol_map):
        values = list(symbol_map.values())
        assert len(values) == len(set(values)), "duplicate symbol values"
        for s in values:
            assert s and s == s.strip()

    def test_hao_2021_identifiers_preserved(self, symbol_map):
        """The Hao-2021 paper identifiers survive the mapping (the fixture's
        own note: ENSG00000081237 = PTPRC/CD45 serves CD45RA + CD45RO)."""
        assert symbol_map.get("ENSG00000081237") == "PTPRC"


class TestScGPTInterface:
    """Constructor / argument validation — no model weights needed."""

    def test_embed_before_fit_raises(self, counts):
        ad = ScGPTAdapter()
        X, genes = counts
        with pytest.raises(RuntimeError, match="fit\\(\\) must be called"):
            ad.embed(X, var_names=genes)

    @needs_stack
    def test_shape_mismatch_raises(self, counts):
        ad = ScGPTAdapter()
        X, genes = counts
        ad.fit(X[:, :5], var_names=genes[:5])
        with pytest.raises(ValueError, match="does not match var_names"):
            ad.embed(X, var_names=genes[:5])  # 191-col X vs 5 fitted names

    @needs_stack
    def test_all_oov_genes_raise(self, counts):
        ad = ScGPTAdapter()
        X, _ = counts
        bogus = [f"NOPE{i}" for i in range(X.shape[1])]
        ad.fit(X, var_names=bogus)
        with pytest.raises(ValueError, match="no input genes are in the"):
            ad.embed(X, var_names=bogus)


@pytest.fixture(scope="module")
def adapter():
    """Frozen whole-human model on CPU (module-scoped: loaded once)."""
    return ScGPTAdapter(device="cpu")


@needs_stack
class TestScGPTEmbedding:
    """Weight-dependent embedding tests (.venv-scgpt + checkpoint)."""

    def test_embed_shape_and_norm(self, adapter, counts):
        X, genes = counts
        emb = adapter.fit(X, var_names=genes).embed()
        assert emb.shape == (X.shape[0], 512)
        assert emb.dtype == np.float64
        norms = np.linalg.norm(emb, axis=1)
        np.testing.assert_allclose(norms, np.ones(X.shape[0]), atol=1e-8)

    def test_embed_is_deterministic(self, adapter, counts):
        X, genes = counts
        e1 = adapter.fit(X, var_names=genes).embed()
        e2 = ScGPTAdapter(device="cpu").fit(X, var_names=genes).embed()
        np.testing.assert_array_equal(e1, e2)

    def test_oov_genes_dropped_columnwise_rows_kept(self, adapter, counts):
        """OOV symbols are dropped column-wise (official id_in_vocab filter);
        every cell still gets exactly one row (1:1 alignment)."""
        X, genes = counts
        genes_ext = list(genes) + ["NOPE_XYZ_1", "NOPE_XYZ_2"]
        X_ext = np.hstack([X, np.ones((X.shape[0], 2))])
        emb = adapter.fit(X_ext, var_names=genes_ext).embed()
        assert emb.shape == (X.shape[0], 512)

    def test_batch_size_invariance(self, adapter, counts):
        """Embeddings must not depend on the batching (order preserved)."""
        X, genes = counts
        e64 = adapter.fit(X, var_names=genes).embed()
        ad2 = ScGPTAdapter(device="cpu", batch_size=7)
        e7 = ad2.fit(X, var_names=genes).embed()
        np.testing.assert_allclose(e64, e7, atol=1e-12)

    @needs_weights
    def test_vocab_coverage_matches_embed_filter(self, adapter, counts):
        _, genes = counts
        kept, dropped = adapter.vocab_coverage(list(genes))
        assert len(kept) == len(genes)  # the fixture covers 191/191
        assert dropped == []

    @needs_weights
    def test_embedding_matches_official_path(self, adapter, tmp_path, counts,
                                              monkeypatch):
        """End-to-end fidelity: the adapter's embeddings must match the
        official ``get_batch_cell_embeddings`` on the same input (the
        Mac-specific deviations — manual batching, no autocast, eager
        attention — are behavior-neutral).

        The official function calls ``os.sched_getaffinity`` (Linux-only) and
        ``torch.cuda.amp.autocast`` (a safe no-op on Mac, verified); the
        former is patched to an empty set so ``num_workers=0`` keeps the
        official DataLoader in-process.

        Bit-exactness requires identical RNG states: scGPT 0.4.3's
        ``preprocess._digitize`` breaks quantile-bin-edge ties with
        ``np.random.rand`` (NumPy global RNG), and the official path never
        seeds it — so the test seeds ``np.random.seed(SEED)`` before the
        official call, matching the adapter's internal seeding (WRITUP).
        """
        import os

        import anndata as ad
        import scipy.sparse as sp
        from scgpt.tasks.cell_emb import get_batch_cell_embeddings

        monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(),
                            raising=False)
        X, genes = counts
        adata = ad.AnnData(X=sp.csr_matrix(X))
        adata.var_names = genes
        adata.var["id_in_vocab"] = [
            adapter._vocab[g] if g in adapter._vocab else -1 for g in genes
        ]
        np.random.seed(SEED)  # _digitize bin-edge tie-breaks (see docstring)
        official = get_batch_cell_embeddings(
            adata,
            cell_embedding_mode="cls",
            model=adapter._model,
            vocab=adapter._vocab,
            max_length=1200,
            batch_size=64,
            model_configs=adapter._args,
            gene_ids=None,
            use_batch_labels=False,
        )
        mine = ScGPTAdapter(device="cpu").fit(X, var_names=genes).embed()
        np.testing.assert_allclose(mine, official, atol=1e-10)


@needs_stack
class TestScGPTDriverSmoke:
    """The zero-shot driver's data path (no weights: dry-run + mapping)."""

    def test_symbol_map_covers_driver_input(self, symbol_map):
        """The driver maps ENSG->symbol with this fixture; every golden RNA
        gene must resolve (else the S0 row would silently drop columns)."""
        import anndata as ad
        from pathlib import Path

        root = Path(__file__).resolve().parents[1]
        a = ad.read_h5ad(str(root / "tests/golden/hao_subset_ci.h5ad"),
                         backed="r")
        try:
            rna = a.var["modality"].astype(str) == "rna"
            ensG = [str(g) for g in a.var_names[rna.to_numpy()]]
        finally:
            a.file.close()
        unmapped = [g for g in ensG if g not in symbol_map]
        assert not unmapped