"""Tests for GeneformerAdapter.finetune() + predict_proba() (G1-G3 ladder).

Gated on torch + transformers (ML environment only, mirroring
tests/test_geneformer_adapter.py); the weight-dependent tests skip when the
locked V2-104M checkpoint is absent (``data/raw/geneformer/Geneformer-V2-104M``).

The ladder (docs/GF_FINETUNE_SPEC.md §3): "head" = frozen backbone + trained
linear head; "partial" = last ``n_layers`` transformer layers + head; "full" =
everything. The G0 frozen probe is NOT a variant — it is the zero-shot path
(fit + embed + the harness's sklearn LogReg) itself.

Run with:  ./.venv-ml/bin/python -m pytest tests/test_geneformer_finetune.py -v
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("transformers", reason="transformers not installed (ML env only)")
pytest.importorskip("torch", reason="torch not installed (ML env only)")

import torch  # noqa: E402

from scseqfm.config import SEED  # noqa: E402
from scseqfm.models.geneformer import DEFAULT_CHECKPOINT, GeneformerAdapter  # noqa: E402
from scseqfm.tokenize import load_gene_dicts  # noqa: E402

needs_weights = pytest.mark.skipif(
    not DEFAULT_CHECKPOINT.exists(),
    reason="Geneformer V2-104M weights not downloaded (data/raw/geneformer)",
)


@pytest.fixture(scope="module")
def gene_ids():
    """40 ENSG gene IDs present in the V2 token dictionary (in-vocab; the
    tokenizer drops OOV genes, so the fixture must use real vocabulary keys)."""
    td = load_gene_dicts()["token"]
    return [g for g in td if g.startswith("ENSG")][:40]


@pytest.fixture(scope="module")
def tiny():
    """48 cells x 40 genes, Poisson(2.0), project seed; 4 balanced classes
    (12 cells each), string labels c0..c3."""
    rng = np.random.default_rng(SEED)
    X = rng.poisson(2.0, size=(48, 40)).astype(np.float64)
    y = np.array([f"c{i % 4}" for i in range(48)])
    return X, y


class TestFinetuneContract:
    """Argument validation — no model weights needed (validation runs before
    the checkpoint load)."""

    def test_predict_proba_requires_finetune(self, gene_ids):
        ad = GeneformerAdapter()
        rng = np.random.default_rng(SEED)
        X = rng.poisson(2.0, size=(8, len(gene_ids))).astype(np.float64)
        with pytest.raises(RuntimeError, match="finetune"):
            ad.predict_proba(X, var_names=gene_ids)

    def test_invalid_variant_raises(self, tiny, gene_ids):
        X, y = tiny
        ad = GeneformerAdapter()
        with pytest.raises(ValueError, match="variant"):
            ad.finetune(X, y, var_names=gene_ids, variant="nope")

    def test_missing_labels_raises(self, tiny, gene_ids):
        X, _ = tiny
        ad = GeneformerAdapter()
        with pytest.raises(ValueError, match="labels"):
            ad.finetune(X, None, var_names=gene_ids)

    def test_invalid_n_layers_raises(self, tiny, gene_ids):
        X, y = tiny
        ad = GeneformerAdapter()
        with pytest.raises(ValueError, match="n_layers"):
            ad.finetune(X, y, var_names=gene_ids, variant="partial", n_layers=0)

    def test_invalid_epochs_raises(self, tiny, gene_ids):
        X, y = tiny
        ad = GeneformerAdapter()
        with pytest.raises(ValueError, match="epochs"):
            ad.finetune(X, y, var_names=gene_ids, epochs=0)

    def test_invalid_batch_size_raises(self, tiny, gene_ids):
        X, y = tiny
        ad = GeneformerAdapter()
        with pytest.raises(ValueError, match="batch_size"):
            ad.finetune(X, y, var_names=gene_ids, batch_size=0)


@needs_weights
class TestFinetuneLadder:
    """Fine-tune behaviour — requires the locked V2-104M weights."""

    def test_head_variant_shapes_and_classes(self, tiny, gene_ids):
        X, y = tiny
        ad = GeneformerAdapter(seed=SEED)
        ad.finetune(X, y, var_names=gene_ids, variant="head", epochs=3)
        probs = ad.predict_proba(X, var_names=gene_ids)
        assert probs.shape == (48, 4)
        assert np.isfinite(probs).all()
        # float32 tolerance: torch.softmax runs in the model's float32 dtype,
        # so row sums deviate from 1.0 by ~1 float32 eps (1.19e-7) — see WRITUP.
        np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-6)
        assert ad.finetune_classes == ["c0", "c1", "c2", "c3"]

    def test_all_variants_run_and_predict(self, tiny, gene_ids):
        X, y = tiny
        for variant in ("head", "partial", "full"):
            ad = GeneformerAdapter(seed=SEED)
            ad.finetune(X, y, var_names=gene_ids, variant=variant, epochs=2)
            probs = ad.predict_proba(X, var_names=gene_ids)
            assert probs.shape == (48, 4), variant
            # float32 tolerance: softmax runs in the model's float32 dtype, so
            # row sums deviate from 1.0 by ~1 float32 eps (1.19e-7) — see WRITUP.
            np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-6)
            assert ad.finetune_classes == ["c0", "c1", "c2", "c3"]

    def test_determinism_same_seed(self, tiny, gene_ids):
        X, y = tiny
        a = GeneformerAdapter(seed=42)
        a.finetune(X, y, var_names=gene_ids, variant="head", epochs=3)
        b = GeneformerAdapter(seed=42)
        b.finetune(X, y, var_names=gene_ids, variant="head", epochs=3)
        pa = a.predict_proba(X, var_names=gene_ids)
        pb = b.predict_proba(X, var_names=gene_ids)
        np.testing.assert_allclose(pa, pb, atol=1e-12)

    def test_seed_sensitivity(self, tiny, gene_ids):
        # Different seeds -> different training outcomes. Magnitude is NOT
        # asserted (documented, not a contract); only that the runs differ.
        X, y = tiny
        for variant in ("head", "partial"):
            def _probs(seed):
                ad = GeneformerAdapter(seed=seed)
                ad.finetune(X, y, var_names=gene_ids, variant=variant, epochs=3)
                return ad.predict_proba(X, var_names=gene_ids)
            assert not np.allclose(_probs(42), _probs(43)), variant

    def test_head_variant_leaves_backbone_bitwise_frozen(self, tiny, gene_ids):
        # The G1 == frozen-probe control: a "head" finetune must not touch a
        # single backbone parameter (frozen + eval mode; BERT LayerNorm is
        # stateless, so no running-stat drift either).
        X, y = tiny
        ad = GeneformerAdapter(seed=SEED)
        ad.fit(X, var_names=gene_ids)  # loads the frozen model
        before = {n: p.detach().clone() for n, p in ad._model.named_parameters()}
        ad.finetune(X, y, var_names=gene_ids, variant="head", epochs=2)
        after = dict(ad._model.named_parameters())
        assert set(before) == set(after)
        for n, p_b in before.items():
            assert torch.equal(p_b, after[n].detach()), n

    def test_partial_variant_moves_only_last_layers(self, tiny, gene_ids):
        X, y = tiny
        n_layers = 2
        ad = GeneformerAdapter(seed=SEED)
        ad.fit(X, var_names=gene_ids)
        before = {n: p.detach().clone() for n, p in ad._model.named_parameters()}
        ad.finetune(X, y, var_names=gene_ids, variant="partial",
                    n_layers=n_layers, epochs=2)
        after = dict(ad._model.named_parameters())
        moved = 0
        for n, p_b in before.items():
            changed = not torch.equal(p_b, after[n].detach())
            is_last = n.startswith(("encoder.layer.10", "encoder.layer.11"))
            assert changed == is_last, n  # exactly the unfrozen layers move
            moved += changed
        assert moved > 0

    def test_full_variant_moves_everything(self, tiny, gene_ids):
        """Full variant moves every backbone parameter the loss touches.

        The two pooler params are the documented exception (WRITUP failure
        case): the V2-104M checkpoint ships no pooler weights (MISSING at
        load -> freshly initialized), and the pooler is not in the loss's
        computation graph — the adapter pools ``last_hidden_state``, while
        ``BertModel.forward`` computes ``pooler_output`` that the adapter
        discards. Their ``.grad`` stays None, and AdamW skips grad-less
        params even with weight_decay > 0, so they never move.
        """
        X, y = tiny
        ad = GeneformerAdapter(seed=SEED)
        ad.fit(X, var_names=gene_ids)
        before = {n: p.detach().clone() for n, p in ad._model.named_parameters()}
        ad.finetune(X, y, var_names=gene_ids, variant="full", epochs=2)
        after = dict(ad._model.named_parameters())
        unmoved = {n for n, p in before.items()
                   if torch.equal(p, after[n].detach())}
        # Exactly the (unused) pooler stays put; every loss-touched param moves.
        assert unmoved == {"pooler.dense.weight", "pooler.dense.bias"}

    def test_embed_after_finetune_reflects_tuned_backbone(self, tiny, gene_ids):
        # Documented side effect: after a partial/full finetune, embed()
        # returns the TUNED backbone's embeddings (eval mode re-asserted).
        X, y = tiny
        ad = GeneformerAdapter(seed=SEED)
        ad.fit(X, var_names=gene_ids)
        emb0 = ad.embed()
        ad.finetune(X, y, var_names=gene_ids, variant="full", epochs=3)
        emb1 = ad.embed()
        assert emb0.shape == emb1.shape == (48, 768)
        assert not np.allclose(emb0, emb1)

    def test_predict_proba_uses_finetune_classes_order(self, tiny, gene_ids):
        # Columns correspond to finetune_classes (sorted training labels), so
        # the harness can score test-only labels as guaranteed misses.
        X, y = tiny
        ad = GeneformerAdapter(seed=SEED)
        ad.finetune(X, y, var_names=gene_ids, variant="head", epochs=2)
        assert ad.finetune_classes == sorted(set(str(v) for v in y))
        # A head trained on all four classes must assign some probability mass
        # to every class column (not degenerate to a single column).
        probs = ad.predict_proba(X, var_names=gene_ids)
        assert (probs.max(axis=0) > 0.0).all()


class TestMpsAttentionDropout:
    """MPS train-mode regression (WRITUP failure case, 2026-12-13 calibration).

    torch's SDPA backend raises ``NotImplementedError: scaled_dot_product_attention
    for MPS does not support dropout`` — the G2/G3 fine-tune rows run the
    backbone in train mode (attention dropout ON), so MPS must load the
    ``eager`` attention path. The adapter pins ``attn_implementation="eager"``
    for MPS devices; these tests pin both the mechanism and the symptom.
    Skipped where MPS is unavailable (CI Linux runners).
    """

    def test_mps_adapter_loads_eager_attention(self, gene_ids):
        if not torch.backends.mps.is_available():
            pytest.skip("MPS not available")
        ad = GeneformerAdapter(device="mps")
        ad.fit(np.zeros((1, len(gene_ids))), var_names=gene_ids)
        assert ad._model.config._attn_implementation == "eager"

    def test_train_mode_forward_on_mps(self, tiny, gene_ids):
        if not torch.backends.mps.is_available():
            pytest.skip("MPS not available")
        X, y = tiny
        ad = GeneformerAdapter(device="mps", seed=SEED)
        # The symptom the fix addresses: a train-mode backbone forward with
        # attention dropout must not raise on MPS.
        ad.finetune(X, y, var_names=gene_ids, variant="partial",
                    n_layers=2, epochs=1)
        probs = ad.predict_proba(X, var_names=gene_ids)
        assert probs.shape == (48, 4)
        assert np.isfinite(probs).all()

