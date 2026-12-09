"""Tests for the scVI/totalVI adapter (VIAdapter).

Gated on scvi-tools being importable: these run in the ML environment
(.venv-ml, Python 3.12 + scvi-tools) and are SKIPPED in the bare test venv
(.venv, Python 3.9) where scvi-tools is not installed. This keeps CI fast and
the 3.9 matrix green while still exercising the real model path locally.

Run with:  ./.venv-ml/bin/python -m pytest tests/test_models_vi.py -v
"""

from __future__ import annotations

import numpy as np
import pytest

scvi = pytest.importorskip("scvi", reason="scvi-tools not installed (ML env only)")

from scseqfm.models.vi import VIAdapter, DependencyMissing  # noqa: E402
from scseqfm.config import SEED  # noqa: E402


@pytest.fixture(scope="module")
def rna_matrix():
    """Small deterministic raw-count matrix (RNA) for fast tests."""
    rng = np.random.default_rng(SEED)
    return rng.poisson(2.0, size=(300, 60)).astype(np.float32)


@pytest.fixture(scope="module")
def adt_matrix():
    rng = np.random.default_rng(SEED + 1)
    return rng.poisson(2.0, size=(300, 30)).astype(np.float32)


class TestVIAdapterInterface:
    def test_invalid_modality_raises(self):
        with pytest.raises(ValueError):
            VIAdapter(modality="not-a-modality")

    def test_embed_before_fit_raises(self, rna_matrix):
        vi = VIAdapter(modality="rna")
        with pytest.raises(RuntimeError):
            vi.embed(rna_matrix)

    def test_default_seed_is_project_seed(self):
        import inspect
        sig = inspect.signature(VIAdapter.__init__)
        assert sig.parameters["seed"].default == SEED == 20200208


class TestSCVIFit:
    def test_fit_embed_shape(self, rna_matrix):
        vi = VIAdapter(modality="rna", n_latent=8, seed=SEED)
        vi.fit(rna_matrix)
        lat = vi.embed()
        assert lat.shape == (rna_matrix.shape[0], 8)
        assert np.isfinite(lat).all()

    def test_deterministic_same_seed(self, rna_matrix):
        vi1 = VIAdapter(modality="rna", n_latent=8, seed=SEED)
        vi1.fit(rna_matrix)
        l1 = vi1.embed()
        vi2 = VIAdapter(modality="rna", n_latent=8, seed=SEED)
        vi2.fit(rna_matrix)
        l2 = vi2.embed()
        np.testing.assert_allclose(l1, l2, atol=1e-6)

    def test_different_seed_differs(self, rna_matrix):
        vi1 = VIAdapter(modality="rna", n_latent=8, seed=SEED)
        vi1.fit(rna_matrix)
        l1 = vi1.embed()
        vi2 = VIAdapter(modality="rna", n_latent=8, seed=SEED + 1)
        vi2.fit(rna_matrix)
        l2 = vi2.embed()
        # different seeds should give different latents (not bit-identical)
        assert not np.allclose(l1, l2, atol=1e-9)


class TestTotalVIFit:
    def test_fit_embed_shape(self, rna_matrix, adt_matrix):
        vi = VIAdapter(modality="multimodal", n_latent=8, seed=SEED)
        vi.fit(rna_matrix, adt=adt_matrix)
        lat = vi.embed()
        assert lat.shape == (rna_matrix.shape[0], 8)
        assert np.isfinite(lat).all()

    def test_deterministic_same_seed(self, rna_matrix, adt_matrix):
        vi1 = VIAdapter(modality="multimodal", n_latent=8, seed=SEED)
        vi1.fit(rna_matrix, adt=adt_matrix)
        l1 = vi1.embed()
        vi2 = VIAdapter(modality="multimodal", n_latent=8, seed=SEED)
        vi2.fit(rna_matrix, adt=adt_matrix)
        l2 = vi2.embed()
        np.testing.assert_allclose(l1, l2, atol=1e-6)

    def test_multimodal_requires_adt(self, rna_matrix):
        vi = VIAdapter(modality="multimodal", seed=SEED)
        with pytest.raises(ValueError):
            vi.fit(rna_matrix)  # no adt -> should raise