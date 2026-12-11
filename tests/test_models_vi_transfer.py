"""Transfer (pretrain -> finetune -> embed) tests for the scVI/totalVI
adapter (``VIAdapter``).

Gated on scvi-tools: these run in the ML environment (``.venv-ml``, Python
3.12 + scvi-tools 1.5.3) and are SKIPPED in the bare 3.9 test venv. CPU-tiny
(synthetic 12-gene studies, <= 3 epochs) — the target is the verified 1.5.3
API semantics, not model quality:

  * pretrain persists ``model.pt`` + ``sidecar.json`` (full recipe record);
    gene-set restriction leaves an alignment record; totalVI requires the
    protein obsm.
  * f0 loads and embeds (the ``is_trained`` fix), is stable across two fresh
    loads, and its latent is batch-composition independent (eval mode).
  * f1 (scArches partial) cannot change the z latent: f1 == f0 exactly —
    the fine-tune procedural control (plan section 4.2).
  * f1b (BN running stats adapt) and f2 (fully unfrozen) move the latent.
  * the freeze pattern is what the plan says: z-encoder BatchNorm frozen in
    f1 (momentum 0, weight requires_grad False), unfrozen in f1b, dropout
    p=0, l_encoder keeps grad.
  * zero gene overlap raises; < 80% of the reference genes warns.
  * the caller's query AnnData is never mutated; ``embed(adata=<row subset
    of the aligned query>)`` works and matches the full extraction (the
    cross-corpus harness pattern).
  * the inference path validates query objects against the source registry
    and does NOT extend (``ValueError: Category X not found in source
    registry`` on unseen donors); ``VIAdapter.embed`` extends the source
    registry's categorical mappings first (the driver's held-out test-donor
    pattern), and z is batch-invariant under the default
    ``encode_covariates=False``.
  * totalVI: the protein channel contract (names + count must match the
    reference exactly).

Verified 1.5.3 facts pinned here (see ``vi.py`` module docstring): the
module sits in EVAL mode after ``fit()`` and after ``load_query_data``;
``load_query_data`` sets ``is_trained_ = False`` (``get_latent_representation``
raises on it); ``save`` writes a single ``model.pt``;
``prepare_query_anndata`` pads/sorts the RNA var only (never the protein
obsm); the generic (SCVI) ``train()`` has no ``lr`` kwarg (it is a
``TrainingPlan`` parameter, passed via ``plan_kwargs``) while
``TOTALVI.train`` has an explicit ``lr``; the protein obsm must match the
reference registry exactly (the setup re-run validates it).

Run with:  ./.venv-ml/bin/python -m pytest tests/test_models_vi_transfer.py -v
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

scvi = pytest.importorskip("scvi", reason="scvi-tools not installed (ML env only)")

import anndata as ad  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from scseqfm.config import SEED  # noqa: E402
from scseqfm.models.vi import VIAdapter  # noqa: E402


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def ref_adata() -> ad.AnnData:
    """Reference corpus: 200 cells x 12 genes, 2 donors."""
    rng = np.random.default_rng(SEED)
    a = ad.AnnData(X=rng.poisson(2.0, size=(200, 12)).astype(np.float32))
    a.var_names = [f"G{i}" for i in range(12)]
    a.obs_names = [f"ref{i}" for i in range(200)]
    a.obs["donor_id"] = np.array(["D1"] * 100 + ["D2"] * 100)
    return a


@pytest.fixture(scope="module")
def query_adata() -> ad.AnnData:
    """Query: 150 cells, 10 of the 12 reference genes (83% ratio — no
    scvi warning), two donors unseen by the reference."""
    rng = np.random.default_rng(SEED + 1)
    a = ad.AnnData(X=rng.poisson(2.0, size=(150, 12)).astype(np.float32))
    a.var_names = [f"G{i}" for i in range(12)]
    a = a[:, [f"G{i}" for i in range(10)]]
    a.obs_names = [f"qry{i}" for i in range(150)]
    a.obs["donor_id"] = np.array(["D3"] * 75 + ["D4"] * 75)
    return a


@pytest.fixture(scope="module")
def matched_query() -> ad.AnnData:
    """Same var space as the reference (12 genes G0-G11) but donors D3/D4,
    which the reference (D1/D2) has never seen. Used by
    TestQueryCategoryExtension to isolate the source-registry category
    extension from the var-alignment (zero-padding) behaviour that
    ``query_adata`` (10 of 12 genes) covers separately. scvi-tools validates
    the query var count against the reference (``_layer_field`` raises on a
    mismatch); the driver never sees this because its queries are gene-set
    restricted to the reference space."""
    rng = np.random.default_rng(SEED + 1)
    a = ad.AnnData(X=rng.poisson(2.0, size=(150, 12)).astype(np.float32))
    a.var_names = [f"G{i}" for i in range(12)]
    a.obs_names = [f"mq{i}" for i in range(150)]
    a.obs["donor_id"] = np.array(["D3"] * 75 + ["D4"] * 75)
    return a


@pytest.fixture(scope="module")
def ref_dir(ref_adata, tmp_path_factory) -> str:
    """The scVI reference, pretrained once and shared by the finetune tests."""
    out = tmp_path_factory.mktemp("scvi_ref")
    VIAdapter(modality="rna", n_latent=8, seed=SEED, device="cpu").pretrain(
        ref_adata, out, batch_key="donor_id", max_epochs=3
    )
    return str(out)


# --------------------------------------------------------------------------- #
# pretrain
# --------------------------------------------------------------------------- #
class TestPretrain:
    def test_persists_model_and_sidecar(self, ref_adata, tmp_path):
        out = tmp_path / "ref"
        vi = VIAdapter(modality="rna", n_latent=8, seed=SEED, device="cpu")
        returned = vi.pretrain(ref_adata, out, batch_key="donor_id", max_epochs=1)
        assert returned == str(out)
        # 1.5.3 persists a single model.pt
        assert (Path(returned) / "model.pt").exists()
        sidecar = json.loads((Path(returned) / "sidecar.json").read_text())
        assert sidecar["model"] == "SCVI"
        assert sidecar["n_obs"] == 200 and sidecar["n_vars"] == 12
        assert sidecar["batch_key"] == "donor_id"
        assert sidecar["n_batch_categories"] == 2
        assert sidecar["seed"] == SEED
        assert "scvi_tools" in sidecar["versions"] and "torch" in sidecar["versions"]
        recipe = sidecar["recipe"]
        assert recipe["train_size"] == 1.0 and recipe["validation_size"] == 0.0
        assert recipe["shuffle_set_split"] is False
        assert recipe["batch_size"] == 128  # scVI plan default
        assert recipe["lr_effective"] == 1e-3  # plan default, not passed
        assert sidecar["gene_set_record"] is None
        z = vi.embed()
        assert z.shape == (200, 8)
        assert np.isfinite(z).all()

    def test_pretrain_gene_set(self, ref_adata, tmp_path):
        out = tmp_path / "ref10"
        vi = VIAdapter(modality="rna", n_latent=8, seed=SEED, device="cpu")
        vi.pretrain(
            ref_adata, out, batch_key="donor_id", max_epochs=1,
            gene_set=[f"G{i}" for i in range(10)],
        )
        sidecar = json.loads((Path(out) / "sidecar.json").read_text())
        assert sidecar["n_vars"] == 10
        assert sidecar["var_names"] == [f"G{i}" for i in range(10)]
        rec = vi.gene_alignment
        assert rec["n_intersection"] == 10
        assert rec["ratio_of_reference"] == 1.0 and rec["n_zero_padded"] == 0
        z = vi.embed()
        assert z.shape == (200, 8)

    def test_totalvi_pretrain_requires_protein(self, ref_adata, tmp_path):
        vi = VIAdapter(modality="multimodal", n_latent=8, seed=SEED, device="cpu")
        with pytest.raises(ValueError, match="protein"):
            vi.pretrain(ref_adata, tmp_path / "x", batch_key="donor_id", max_epochs=1)

    def test_totalvi_sidecar(self, tmp_path):
        rng = np.random.default_rng(SEED + 2)
        a = ad.AnnData(X=rng.poisson(2.0, size=(160, 12)).astype(np.float32))
        a.var_names = [f"H{i}" for i in range(12)]
        a.obs_names = [f"tref{i}" for i in range(160)]
        a.obsm["protein"] = pd.DataFrame(
            rng.poisson(1.0, size=(160, 6)).astype(np.float32),
            index=a.obs_names, columns=[f"P{i}" for i in range(6)],
        )
        a.obs["donor_id"] = np.array(["T1"] * 80 + ["T2"] * 80)
        out = tmp_path / "tref"
        vi = VIAdapter(modality="multimodal", n_latent=8, seed=SEED, device="cpu")
        vi.pretrain(a, out, batch_key="donor_id", max_epochs=1)
        sidecar = json.loads((Path(out) / "sidecar.json").read_text())
        assert sidecar["model"] == "TOTALVI"
        assert sidecar["recipe"]["batch_size"] == 256  # totalVI plan default
        assert sidecar["recipe"]["lr_effective"] == 4e-3  # TOTALVI.train default
        assert sidecar["recipe"]["reduce_lr_on_plateau"] is False  # the P0 fix


# --------------------------------------------------------------------------- #
# finetune: f0 (frozen probe)
# --------------------------------------------------------------------------- #
class TestFinetuneF0:
    def test_probe_load_and_embed(self, ref_dir, query_adata):
        vi = VIAdapter(modality="rna", n_latent=8, seed=SEED, device="cpu")
        vi.finetune(query_adata, ref_dir, variant="f0")
        z = vi.embed()
        assert z.shape == (150, 8)
        assert np.isfinite(z).all()
        assert vi._model.module.training is False  # eval-mode extraction
        # the alignment record is exposed for the results JSON
        rec = vi.gene_alignment
        assert rec["n_reference"] == 12
        assert rec["n_intersection"] == 10
        assert rec["n_zero_padded"] == 2
        np.testing.assert_allclose(rec["ratio_of_reference"], 10 / 12, atol=1e-6)

    def test_stable_across_two_fresh_loads(self, ref_dir, query_adata):
        lats = []
        for _ in range(2):
            vi = VIAdapter(modality="rna", n_latent=8, seed=SEED, device="cpu")
            vi.finetune(query_adata, ref_dir, variant="f0")
            lats.append(vi.embed())
        np.testing.assert_allclose(lats[0], lats[1], atol=1e-8)

    def test_eval_mode_batch_composition_independence(self, ref_dir, query_adata):
        """Eval-mode BatchNorm uses running stats: the latent must not depend
        on minibatch composition (train-mode BN would leak it)."""
        vi = VIAdapter(modality="rna", n_latent=8, seed=SEED, device="cpu")
        vi.finetune(query_adata, ref_dir, variant="f0")
        q = vi._model.adata
        # use the underlying model directly for the batch-size comparison
        vi._model.module.eval()
        import torch as _t
        with _t.no_grad():
            a = vi._model.adata
            z64 = np.asarray(vi._model.get_latent_representation(a, batch_size=64))
            z32 = np.asarray(vi._model.get_latent_representation(a, batch_size=32))
        np.testing.assert_allclose(z64, z32, atol=1e-6)

    def test_row_subset_embed_matches_full(self, ref_dir, query_adata):
        """The harness pattern: fine-tune, then embed a row subset of the
        aligned query (manager keys survive row slicing in 1.5.3)."""
        vi = VIAdapter(modality="rna", n_latent=8, seed=SEED, device="cpu")
        vi.finetune(query_adata, ref_dir, variant="f0")
        q = vi._model.adata
        z_full = vi.embed(adata=q)
        z_sub = vi.embed(adata=q[:50])
        assert z_sub.shape == (50, 8)
        np.testing.assert_allclose(z_sub, z_full[:50], atol=1e-6)

    def test_caller_adata_not_mutated(self, ref_dir, query_adata):
        before_uns = dict(query_adata.uns)
        before_var = list(query_adata.var_names)
        before_obs_cols = list(query_adata.obs.columns)
        vi = VIAdapter(modality="rna", n_latent=8, seed=SEED, device="cpu")
        vi.finetune(query_adata, ref_dir, variant="f0")
        assert dict(query_adata.uns) == before_uns
        assert list(query_adata.var_names) == before_var
        assert list(query_adata.obs.columns) == before_obs_cols


# --------------------------------------------------------------------------- #
# query-category extension (the held-out test-donor pattern)
# --------------------------------------------------------------------------- #
class TestQueryCategoryExtension:
    """scvi-tools 1.5.3 validates every query object against the source
    registry's categorical mapping and raises ``ValueError: Category X not
    found in source registry`` on unseen categories — the INFERENCE path
    (``get_latent_representation`` → ``_validate_anndata`` →
    ``transfer_fields``) never extends; only the transfer path (the
    ``load_query_data`` setup re-run, ``extend_categories=True``) does. The
    driver's pattern — finetune on train-donor cells, then embed the
    held-out test-donor cells (``scripts/run_transfer.py``) — presents
    categories the reference never saw, so ``VIAdapter.embed`` extends the
    source registry's categorical mappings first (the same semantics the load
    path uses). With the 1.5.3 default ``encode_covariates=False`` the
    encoder ignores batch codes entirely: the extension is a validation-layer
    fix, and z is batch-invariant (pinned below)."""

    def test_embed_held_out_test_donors(self, ref_dir, matched_query):
        """The driver's exact pattern: finetune on the train-donor cells,
        then embed the test-donor cells — donors unknown to the reference.
        Without the source-registry extension this raises
        ``ValueError: Category D4 not found in source registry``."""
        train = matched_query[matched_query.obs["donor_id"] == "D3"]
        test = matched_query[matched_query.obs["donor_id"] == "D4"]
        vi = VIAdapter(modality="rna", n_latent=8, seed=SEED, device="cpu")
        vi.finetune(train, ref_dir, variant="f1", max_epochs=1)
        z_test = vi.embed(adata=test)
        assert z_test.shape == (75, 8)
        assert np.isfinite(z_test).all()
        # the train cells still embed consistently through the same adapter
        z_train = vi.embed(adata=train)
        assert z_train.shape == (75, 8)

    def test_registry_learns_new_categories(self, ref_dir, matched_query):
        """After embedding unknown categories, the source registry knows them
        (the extension is in-place on the live manager registry)."""
        train = matched_query[matched_query.obs["donor_id"] == "D3"]
        test = matched_query[matched_query.obs["donor_id"] == "D4"]
        vi = VIAdapter(modality="rna", n_latent=8, seed=SEED, device="cpu")
        vi.finetune(train, ref_dir, variant="f0")
        vi.embed(adata=test)
        fr = vi._model.adata_manager._registry["field_registries"]
        mapping = [str(c) for c in fr["batch"]["state_registry"]["categorical_mapping"]]
        assert sorted(mapping) == ["D1", "D2", "D3", "D4"]
        # ...and a second embed of the same cells is stable (no re-extension
        # drift): identical latents
        z1 = vi.embed(adata=test)
        z2 = vi.embed(adata=test)
        np.testing.assert_array_equal(z1, z2)

    def test_z_is_batch_invariant(self, ref_dir, matched_query):
        """1.5.3 default ``encode_covariates=False``: the encoder ignores
        batch codes — z is EXACTLY identical for the same cells under any
        donor label (the extension changes validation, not the latent)."""
        vi = VIAdapter(modality="rna", n_latent=8, seed=SEED, device="cpu")
        vi.finetune(matched_query, ref_dir, variant="f0")
        z_orig = vi.embed(adata=matched_query[:50])
        relabeled = matched_query[:50].copy()
        relabeled.obs["donor_id"] = "D9"  # category unknown to the reference
        z_relabeled = vi.embed(adata=relabeled)
        np.testing.assert_array_equal(z_orig, z_relabeled)

    def test_totalvi_z_is_batch_invariant(self, totalvi_ref, totalvi_query):
        """Assistant decision 2026-12-11 (user-confirmed): totalVI is
        batch-invariant — its latent
        never consumes donor batch codes (the adapter ignores ``batch_key`` for
        the multimodal modality, matching scVI's ``encode_covariates=False``),
        so z is EXACTLY identical for the same cells under any donor label.
        This is what makes the scVI-vs-totalVI gap isolate the modality effect
        (RNA vs RNA+ADT) rather than batch handling, and it is also what lets
        the held-out test donors embed at all (the reference never saw them, so
        there are no learned per-donor parameters to apply)."""
        vi = VIAdapter(modality="multimodal", n_latent=8, seed=SEED, device="cpu")
        vi.finetune(totalvi_query, totalvi_ref, variant="f0")
        z_orig = vi.embed(adata=totalvi_query[:50])
        relabeled = totalvi_query[:50].copy()
        relabeled.obs["donor_id"] = "T9"  # category the reference never saw
        z_relabeled = vi.embed(adata=relabeled)
        np.testing.assert_array_equal(z_orig, z_relabeled)

    def test_totalvi_embed_held_out_test_donors(self, totalvi_ref, totalvi_query):
        """The driver's totalVI pattern: finetune on the train-donor cells,
        then embed the held-out test donors. Because totalVI is batch-invariant
        (no batch field), the unknown test-donor categories need no registry
        extension — the embed succeeds without the one-hot num_classes wall."""
        train = totalvi_query[totalvi_query.obs["donor_id"] == "T3"]
        test = totalvi_query[totalvi_query.obs["donor_id"] == "T4"]
        vi = VIAdapter(modality="multimodal", n_latent=8, seed=SEED, device="cpu")
        vi.finetune(train, totalvi_ref, variant="f0")
        z = vi.embed(adata=test)
        assert z.shape == (60, 8)
        assert np.isfinite(z).all()


# --------------------------------------------------------------------------- #
# finetune: the freeze ladder f1 / f1b / f2
# --------------------------------------------------------------------------- #
class TestFinetuneLadder:
    def _z_encoder_bns(self, module):
        return [
            mm
            for _, mm in module.z_encoder.encoder.named_modules()
            if isinstance(mm, torch.nn.BatchNorm1d)
        ]

    def test_f1_freeze_pattern(self, ref_dir, query_adata):
        vi = VIAdapter(modality="rna", n_latent=8, seed=SEED, device="cpu")
        vi.finetune(query_adata, ref_dir, variant="f1", max_epochs=1)
        m = vi._model.module
        # z-encoder BatchNorm frozen: running stats frozen + affine frozen
        bns = self._z_encoder_bns(m)
        assert bns, "1.5.3 scVI z-encoder must contain BatchNorm1d"
        assert all(mm.momentum == 0 for mm in bns)
        assert all(mm.weight.requires_grad is False for mm in bns)
        # dropout frozen where it affects the z path (deterministic fine-tune,
        # AGENTS section 1). NOTE: scvi's keep-grad skip also skips the
        # l_encoder subtree, so l_encoder's own dropout stays at p=0.1 — scvi's
        # intended behavior; l does not enter the z latent, so it is inert for
        # the evaluation (the f1 == f0 latent invariant below is the check).
        z_drops = [
            mm
            for _, mm in m.z_encoder.named_modules()
            if isinstance(mm, torch.nn.Dropout)
        ]
        assert z_drops and all(d.p == 0 for d in z_drops)
        # l_encoder (library size) keeps gradients (1.5.3: FCLayers is a plain
        # nn.Module — locate its first Linear structurally, not by index)
        l_enc_linear = next(
            mm for _, mm in m.l_encoder.named_modules() if isinstance(mm, torch.nn.Linear)
        )
        assert l_enc_linear.weight.requires_grad is True
        # the module is back in eval mode after the fit
        assert m.training is False

    def test_f1_cannot_change_the_latent(self, ref_dir, query_adata):
        """The plan's F1 row: 1.5.3 scArches-partial freezes the entire z
        encoder (all FCLayers linears gradient-zeroed, BN frozen), so the z
        latent after fine-tuning is EXACTLY the f0 probe's latent. F1 is the
        procedural control."""
        z0, z1 = [], []
        for _ in range(2):
            v0 = VIAdapter(modality="rna", n_latent=8, seed=SEED, device="cpu")
            v0.finetune(query_adata, ref_dir, variant="f0")
            z0.append(v0.embed())
            v1 = VIAdapter(modality="rna", n_latent=8, seed=SEED, device="cpu")
            v1.finetune(query_adata, ref_dir, variant="f1", max_epochs=2)
            z1.append(v1.embed())
        np.testing.assert_allclose(z1[0], z0[0], atol=1e-8)
        # and the f1 refit is itself deterministic
        np.testing.assert_allclose(z1[0], z1[1], atol=1e-6)

    def test_f1b_bn_adapts(self, ref_dir, query_adata):
        vi = VIAdapter(modality="rna", n_latent=8, seed=SEED, device="cpu")
        vi.finetune(query_adata, ref_dir, variant="f1b", max_epochs=2)
        m = vi._model.module
        bns = self._z_encoder_bns(m)
        assert all(mm.momentum != 0 for mm in bns)
        assert all(mm.weight.requires_grad is True for mm in bns)
        # ...and the adaptation measurably moves the latent (vs f0)
        v0 = VIAdapter(modality="rna", n_latent=8, seed=SEED, device="cpu")
        v0.finetune(query_adata, ref_dir, variant="f0")
        max_diff = float(np.abs(vi.embed() - v0.embed()).max())
        assert max_diff > 0.0

    def test_f2_full_finetune_moves_the_latent(self, ref_dir, query_adata):
        vi = VIAdapter(modality="rna", n_latent=8, seed=SEED, device="cpu")
        vi.finetune(query_adata, ref_dir, variant="f2", max_epochs=2)
        v0 = VIAdapter(modality="rna", n_latent=8, seed=SEED, device="cpu")
        v0.finetune(query_adata, ref_dir, variant="f0")
        assert float(np.abs(vi.embed() - v0.embed()).max()) > 0.0

    def test_invalid_variant_raises(self, ref_dir, query_adata):
        vi = VIAdapter(modality="rna", n_latent=8, seed=SEED, device="cpu")
        with pytest.raises(ValueError, match="variant"):
            vi.finetune(query_adata, ref_dir, variant="f9")


# --------------------------------------------------------------------------- #
# error / warning paths
# --------------------------------------------------------------------------- #
class TestAlignmentGuardrails:
    def test_zero_gene_overlap_raises(self, ref_dir, query_adata):
        q = query_adata.copy()
        q.var_names = [f"Z{i}" for i in range(len(q.var_names))]
        vi = VIAdapter(modality="rna", n_latent=8, seed=SEED, device="cpu")
        # the project-level align_gene_space guard fires first (its message is
        # more actionable); scvi's prepare would raise its own on the full call
        with pytest.raises(ValueError, match="gene-space alignment failed"):
            vi.finetune(q, ref_dir, variant="f0")

    def test_low_ratio_warns(self, ref_dir, query_adata):
        q = query_adata[:, [f"G{i}" for i in range(5)]].copy()  # 5/12 = 42%
        vi = VIAdapter(modality="rna", n_latent=8, seed=SEED, device="cpu")
        with pytest.warns(UserWarning, match="zero columns"):
            vi.finetune(q, ref_dir, variant="f0")
        # and the record carries the ratio for the results JSON
        assert vi.gene_alignment["ratio_of_reference"] < 0.8


# --------------------------------------------------------------------------- #
# totalVI transfer (the protein channel contract)
# --------------------------------------------------------------------------- #
@pytest.fixture()
def totalvi_ref():
    """totalVI reference: 12 genes + 6 protein channels, 2 donors."""
    import tempfile

    rng = np.random.default_rng(SEED + 2)
    a = ad.AnnData(X=rng.poisson(2.0, size=(160, 12)).astype(np.float32))
    a.var_names = [f"H{i}" for i in range(12)]
    a.obs_names = [f"tref{i}" for i in range(160)]
    a.obsm["protein"] = pd.DataFrame(
        rng.poisson(1.0, size=(160, 6)).astype(np.float32),
        index=a.obs_names, columns=[f"P{i}" for i in range(6)],
    )
    a.obs["donor_id"] = np.array(["T1"] * 80 + ["T2"] * 80)
    out = Path(tempfile.mkdtemp()) / "tref"
    VIAdapter(modality="multimodal", n_latent=8, seed=SEED, device="cpu").pretrain(
        a, out, batch_key="donor_id", max_epochs=2
    )
    return str(out)


@pytest.fixture()
def totalvi_query():
    rng = np.random.default_rng(SEED + 3)
    a = ad.AnnData(X=rng.poisson(2.0, size=(120, 12)).astype(np.float32))
    a.var_names = [f"H{i}" for i in range(12)]
    a.obsm["protein"] = pd.DataFrame(
        rng.poisson(1.0, size=(120, 6)).astype(np.float32),
        index=[f"tq{i}" for i in range(120)],
        columns=[f"P{i}" for i in range(6)],
    )
    a.obs["donor_id"] = np.array(["T3"] * 60 + ["T4"] * 60)
    return a


class TestTotalVITransfer:
    def test_f0_same_channels(self, totalvi_ref, totalvi_query):
        vi = VIAdapter(modality="multimodal", n_latent=8, seed=SEED, device="cpu")
        vi.finetune(totalvi_query, totalvi_ref, variant="f0")
        z = vi.embed()
        assert z.shape == (120, 8)
        assert np.isfinite(z).all()

    def test_missing_channel_raises(self, totalvi_ref, totalvi_query):
        q = totalvi_query.copy()
        q.obsm["protein"] = q.obsm["protein"].iloc[:, :5]  # 5 of 6 channels
        vi = VIAdapter(modality="multimodal", n_latent=8, seed=SEED, device="cpu")
        with pytest.raises(ValueError, match="protein"):
            vi.finetune(q, totalvi_ref, variant="f0")

    def test_reordered_channels_raise(self, totalvi_ref, totalvi_query):
        q = totalvi_query.copy()
        cols = [f"P{5 - i}" for i in range(6)]  # same names, reversed order
        q.obsm["protein"] = q.obsm["protein"][cols]
        vi = VIAdapter(modality="multimodal", n_latent=8, seed=SEED, device="cpu")
        with pytest.raises(ValueError, match="column names|channel mismatch"):
            vi.finetune(q, totalvi_ref, variant="f0")
