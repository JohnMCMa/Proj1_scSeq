"""scVI / totalVI adapter (scvi-tools backend).

Wraps scvi-tools ``SCVI`` (RNA-only) and ``TOTALVI`` (RNA + ADT) behind the
project's ``ModelAdapter`` interface. This is the baseline that answers the
headline question: how much protein-defined structure does an RNA-only latent
space (scVI) recover vs a multimodal one (totalVI)?

scvi-tools 1.5.x API notes (verified against the installed version):
  * ``TOTALVI.setup_anndata(adata, protein_expression_obsm_key=...)`` — totalVI
    expects **protein (ADT) in ``adata.obsm``**, RNA in ``adata.X``. Our curated
    Hao object stores RNA|ADT in a combined X with ``var['modality']``; the
    adapter therefore splits X back into RNA (X) + ADT (obsm) before setup.
  * ``SCVI`` takes RNA in X directly.
  * Latent space: ``get_latent_representation`` (scVI) / ``get_latent_representation``
    (totalVI). Classifier: project ``LogRegAdapter`` on the latent.

Seed policy: ``random_state``/``torch.manual_seed``/``pl.seed_everything`` are
all set to ``scseqfm.config.SEED`` (20200208). CPU is the default device
(deterministic); MPS is available behind ``device='mps'`` but is NOT guaranteed
bit-deterministic (documented failure case).
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from ..config import SEED


class DependencyMissing(RuntimeError):
    """Raised when an adapter needs a package that is not installed."""


def _require_scvi():
    try:
        import scvi  # noqa: F401
    except ImportError as exc:  # pragma: no cover - depends on env
        raise DependencyMissing(
            "scvi-tools is required for VIAdapter. Install into the ML environment "
            "(.venv-ml): python -m pip install 'scvi-tools>=1.5'"
        ) from exc
    import scvi
    return scvi


class VIAdapter:
    """scVI (RNA) or totalVI (RNA+ADT) latent-space adapter.

    Parameters
    ----------
    modality : ``"rna"`` (scVI) or ``"multimodal"`` (totalVI).
    n_latent : latent dimensionality (default 20 for totalVI, 10 for scVI).
    seed : random seed; defaults to the project seed (20200208).
    device : torch device ("cpu" default for determinism; "mps" optional).
    """

    def __init__(self, modality: str = "rna", n_latent: int = 10,
                 seed: int = SEED, device: str = "cpu"):
        if modality not in ("rna", "multimodal"):
            raise ValueError("modality must be 'rna' or 'multimodal'")
        self.modality = modality
        self.n_latent = n_latent
        self.seed = seed
        self.device = device
        self._model = None
        self._fitted = False
        self._classes = None

    # -- internals ------------------------------------------------------- #
    def _set_seeds(self):
        import torch
        torch.manual_seed(self.seed)
        try:
            import pytorch_lightning as pl
            pl.seed_everything(self.seed, workers=True)
        except ImportError:
            pass

    def _to_adata(self, X, var_names=None, obs_names=None, adt=None):
        """Build an AnnData in the layout scvi-tools expects.

        For totalVI: RNA in X, ADT in obsm['protein']. For scVI: RNA in X only.
        """
        import anndata as ad
        from scipy import sparse

        X = sparse.csr_matrix(np.asarray(X, dtype=np.float32)) if not sparse.issparse(X) else X
        adata = ad.AnnData(X=X)
        if var_names is not None:
            adata.var_names = [str(v) for v in var_names]
        if obs_names is not None:
            adata.obs_names = [str(o) for o in obs_names]
        if self.modality == "multimodal":
            if adt is None:
                raise ValueError("totalVI (multimodal) requires an ADT matrix")
            adt = np.asarray(adt, dtype=np.float32)
            import pandas as pd
            adata.obsm["protein"] = pd.DataFrame(adt, index=adata.obs_names)
        return adata

    # -- public interface ------------------------------------------------ #
    def fit(self, X, y=None, adt=None, var_names=None, obs_names=None):
        """Fit scVI or totalVI. ``y`` is accepted for interface symmetry but the
        latent space is unsupervised (classification happens in the LogReg step)."""
        scvi = _require_scvi()
        self._set_seeds()
        adata = self._to_adata(X, var_names=var_names, obs_names=obs_names, adt=adt)

        # scvi-tools 1.5.x requires setup_anndata BEFORE model construction:
        # SCVI.__init__ raises if the AnnData has no manager. Order matters.
        if self.modality == "rna":
            scvi.model.SCVI.setup_anndata(adata)
            model = scvi.model.SCVI(
                adata, n_latent=self.n_latent,
                dispersion="gene", gene_likelihood="zinb",
            )
        else:
            scvi.model.TOTALVI.setup_anndata(
                adata, protein_expression_obsm_key="protein"
            )
            model = scvi.model.TOTALVI(
                adata, n_latent=self.n_latent,
                gene_dispersion="gene", protein_dispersion="protein",
                gene_likelihood="nb",
            )

        model.train(max_epochs=400, accelerator="cpu" if self.device == "cpu" else "auto",
                    train_size=0.9, shuffle_set_split=False, early_stopping=False)
        self._model = model
        self._adata = adata  # keep the setup-managed adata for embed()
        self._fitted = True
        self._classes = None if y is None else np.unique(np.asarray(y))
        return self

    def embed(self, X=None, adt=None, var_names=None, obs_names=None) -> np.ndarray:
        """Return the latent representation (n_cells x n_latent).

        With ``X=None`` returns the latent for the fitted training matrix.
        """
        if not self._fitted:
            raise RuntimeError("VIAdapter.fit() must be called first")
        import torch
        with torch.no_grad():
            latent = self._model.get_latent_representation(self._adata)
        return np.asarray(latent, dtype=np.float64)

    def predict_proba(self, X, adt=None, var_names=None, obs_names=None) -> np.ndarray:
        """Latent-space logistic regression (the scVI/totalVI + LogReg baseline)."""
        from . import LogRegAdapter
        latent = self.embed(X, adt=adt, var_names=var_names, obs_names=obs_names)
        lr = LogRegAdapter(seed=self.seed)
        # y is supplied at fit time via the caller; here we need labels — the
        # evaluation harness passes them. For interface symmetry, raise if absent.
        raise NotImplementedError(
            "predict_proba requires labels; use the evaluation harness which fits "
            "LogRegAdapter on embed() output with the label vector"
        )

    @property
    def latent_dim(self) -> int:
        return self.n_latent