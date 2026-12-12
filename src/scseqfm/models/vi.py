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

Transfer (scArches) API notes (verified against scvi-tools 1.5.3, 2026-12-10 —
see ``docs/FINETUNE_PLAN.md`` Appendix A):
  * ``ModelCls.prepare_query_anndata(adata, reference_model, inplace=False)``
    zero-pads reference genes missing from the query and reorders the query's
    var to the reference's exact order. It raises on zero gene overlap and warns
    when the query carries < 80% of reference genes.
  * ``ModelCls.load_query_data(adata, reference_model, unfrozen=..., freeze_*)``
    loads the reference weights into a model on the query. With
    ``unfrozen=True`` everything is trainable. With the defaults (the f1
    partial, 1.5.3 semantics of ``_set_params_online_update``): ``l_encoder``
    + (totalVI) protein background keep grad; ALL linear layers of each
    ``FCLayers`` block get gradient-zeroing hooks; BatchNorm is frozen
    (``momentum=0``, weight/bias ``requires_grad=False``); Dropout → p=0 with
    ``freeze_dropout=True``. With ``batch_representation="one-hot"`` (the
    scVI/totalVI default) there is no learnable batch embedding in the module,
    so **f1 cannot change the z latent at all: f1 ≡ f0** (verified: max
    latent diff 0.0; f1b's BN-adapt and f2 move it).
  * ``ModelCls.save(dir, save_anndata=False)`` persists the reference (weights
    only — never embed the corpus); 1.5.3 writes a single ``model.pt``.
    ``ModelCls.load_query_data(adata, reference_model=dir)`` reloads it,
    re-running the saved ``setup_anndata`` (``extend_categories=True`` — new
    batch categories are allowed) in place on the query.
  * **The inference path validates against the source registry and does NOT
    extend:** ``get_latent_representation(query)`` raises
    ``ValueError: Category X not found in source registry`` for categorical
    categories the reference never saw — only the transfer path (the
    ``load_query_data`` setup re-run) extends. The harness embeds held-out
    test donors as a separate query object, so ``embed(adata=...)`` extends
    the source registry's categorical mappings first
    (``_extend_source_categories`` — the same ``extend_categories=True``
    semantics the load path uses). With the 1.5.3 default
    ``encode_covariates=False`` the encoder ignores batch codes entirely
    (verified: z is batch-invariant, max|Δz| = 0.0 across donor labels), so
    the extension affects validation only, not the latent.
  * ``load_query_data`` leaves ``is_trained_ = False``, on which
    ``get_latent_representation`` raises RuntimeError — the adapter sets the
    public ``model.is_trained = True`` after loading (the loaded weights are
    the trained reference's).
  * **``train()`` API asymmetry**: in 1.5.3 the generic (SCVI) ``train()``
    has NO ``lr`` parameter — the learning rate belongs to the
    ``TrainingPlan`` and must be passed as ``plan_kwargs={"lr": ...}``
    (passing ``lr=`` leaks into Lightning's ``Trainer`` and raises).
    ``TOTALVI`` overrides ``train()`` with an explicit ``lr=4e-3`` parameter
    (plus ``reduce_lr_on_plateau=True`` / ``early_stopping=True`` defaults
    that the recipe disables). The adapter routes lr per class.
  * **Inference mode**: ``get_latent_representation`` does NOT call
    ``module.eval()`` itself. Verified in 1.5.3: Lightning ends ``train()``
    in EVAL mode, and ``load_query_data`` explicitly calls
    ``model.module.eval()`` after loading the reference weights, so both the
    from-scratch and the transfer paths sit in eval mode when idle (the
    committed headline numbers are eval-mode). The danger of a TRAIN-mode
    forward (measured on a manual ``module.train()`` toggle): BatchNorm uses
    per-minibatch statistics (max latent shift ~1.35 — the latent depends on
    minibatch composition) AND updates its running stats (momentum>0 →
    ~0.016 latent drift on subsequent eval-mode extractions). The adapter
    calls ``model.module.eval()`` before every extraction: a verified no-op on
    the 1.5.3 paths, a guarantee if a future scvi version drops the explicit
    call.

Seed policy: ``random_state``/``torch.manual_seed``/``pl.seed_everything`` are
all set to ``scseqfm.config.SEED`` (20200208). CPU is the default device
(deterministic); MPS is available behind ``device='mps'`` but is NOT guaranteed
bit-deterministic (documented failure case).
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from ..config import SEED


class DependencyMissing(RuntimeError):
    """Raised when an adapter needs a package that is not installed."""


def align_gene_space(query_names: Sequence, reference_names: Sequence) -> dict:
    """Pure gene-space alignment record (no torch/scvi — testable in the 3.9 venv).

    The auditable bookkeeping behind scvi-tools' ``prepare_query_anndata``: after
    alignment the query's var order is exactly the reference's order, reference
    genes missing from the query are zero-padded, and query-only genes are
    dropped. This function computes and returns the record (counts + ratios +
    the affected gene lists) that the transfer harness persists per row, and
    fails fast on zero overlap — the same condition scvi-tools raises on.

    Returns a dict with:
      * ``n_reference`` / ``n_query`` / ``n_intersection``
      * ``ratio_of_reference`` — |query ∩ ref| / |ref|; scvi-tools warns when
        this is < 0.8 (``MIN_VAR_NAME_RATIO``). This is the number that gates
        the "heavily zero-padded" design rule in ``docs/FINETUNE_PLAN.md`` §3.
      * ``ratio_of_query`` — |query ∩ ref| / |query|; the fraction of the
        query's genes that carry real signal after alignment.
      * ``n_zero_padded`` / ``zero_padded_genes`` — reference genes that will
        be all-zero columns in the aligned query.
      * ``n_dropped_query_only`` / ``dropped_query_only_genes`` — query genes
        absent from the reference (silently dropped by scvi-tools).
    """
    q = [str(g) for g in query_names]
    r = [str(g) for g in reference_names]
    qset, rset = set(q), set(r)
    inter = qset & rset
    if not inter:
        raise ValueError(
            f"gene-space alignment failed: 0 of {len(rset)} reference genes found "
            f"in the {len(qset)}-gene query (check that both are Ensembl-keyed)"
        )
    return {
        "n_reference": len(rset),
        "n_query": len(qset),
        "n_intersection": len(inter),
        "ratio_of_reference": round(len(inter) / len(rset), 6),
        "ratio_of_query": round(len(inter) / len(qset), 6),
        "n_zero_padded": len(rset - qset),
        "n_dropped_query_only": len(qset - rset),
        "zero_padded_genes": sorted(rset - qset),
        "dropped_query_only_genes": sorted(qset - rset),
    }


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

    #: fine-tune variants (docs/FINETUNE_PLAN.md §4.2): f0 = frozen probe
    #: (load only, no training), f1 = scArches partial + dropout frozen,
    #: f1b = f1 + encoder batch-norm running stats adapt, f2 = fully unfrozen.
    TRANSFER_VARIANTS = ("f0", "f1", "f1b", "f2")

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
        self._reference_dir: Optional[str] = None
        self._gene_alignment: Optional[dict] = None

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

        # accelerator must be the explicit device string, NOT "auto": Lightning
        # downgrades "auto" to "cpu" on macOS even though MPS is available
        # ("GPU available but not used" warning). pretrain/finetune already pass
        # the device explicitly; fit() must too, or from-scratch rows silently
        # train on CPU while the transfer rows use MPS.
        model.train(max_epochs=400, accelerator=self.device,
                    train_size=0.9, shuffle_set_split=False, early_stopping=False)
        self._model = model
        self._adata = adata  # keep the setup-managed adata for embed()
        self._fitted = True
        self._classes = None if y is None else np.unique(np.asarray(y))
        return self

    def embed(self, X=None, adt=None, var_names=None, obs_names=None,
              adata=None) -> np.ndarray:
        """Return the latent representation (n_cells x n_latent).

        Resolution order: explicit ``adata`` (a query object, e.g. after
        :meth:`finetune` or a row-subset of it) > ``X``/``adt`` (builds a
        from-scratch-layout object) > the object last fitted/pretrained/
        finetuned on.

        An explicit ``adata`` may carry categorical categories the reference
        never saw (the harness embeds held-out test donors); scvi-tools 1.5.3
        validates query objects against the source registry and raises on
        unseen categories, so this method first extends the source registry's
        categorical mappings (:meth:`_extend_source_categories` — the
        ``extend_categories=True`` semantics the ``load_query_data`` path
        uses). The extension does not change the latent under the default
        ``encode_covariates=False`` (the encoder ignores batch codes).
        """
        if self._model is None:
            raise RuntimeError(
                "VIAdapter.fit()/pretrain()/finetune() must be called first"
            )
        import torch
        # Inference semantics: get_latent_representation does NOT call
        # module.eval(). Verified in 1.5.3 (see module docstring): both the
        # from-scratch and transfer paths sit in EVAL mode when idle, so this
        # is a no-op today — kept as the version-proof guarantee that every
        # extraction uses BatchNorm running stats (never per-minibatch stats,
        # never a running-stat update).
        self._model.module.eval()
        if adata is not None:
            self._extend_source_categories(adata)
            target = adata
        elif X is not None:
            target = self._to_adata(X, var_names=var_names, obs_names=obs_names, adt=adt)
            scvi = _require_scvi()
            if self.modality == "rna":
                scvi.model.SCVI.setup_anndata(target)
            else:
                scvi.model.TOTALVI.setup_anndata(target, protein_expression_obsm_key="protein")
        else:
            target = self._adata
        with torch.no_grad():
            latent = self._model.get_latent_representation(target, give_mean=True, mc_samples=1)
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

    # -- transfer API (docs/FINETUNE_PLAN.md §8) -------------------------- #
    def _model_cls(self, scvi):
        return scvi.model.SCVI if self.modality == "rna" else scvi.model.TOTALVI

    @staticmethod
    def _subset_genes(adata, gene_set: Sequence) -> "tuple":
        """Restrict ``adata`` to ``gene_set`` (order-preserving); return
        (subset, record). Pure — no torch. Raises on zero overlap."""
        keep = [str(g) for g in adata.var_names if str(g) in set(map(str, gene_set))]
        rec = align_gene_space(keep, list(gene_set))  # query=kept, ref=gene_set
        sub = adata[:, adata.var_names.isin(keep)].copy()
        return sub, rec

    @staticmethod
    def _read_sidecar(reference_dir) -> dict:
        """The recipe sidecar written by :meth:`pretrain` ({} if absent)."""
        p = Path(reference_dir) / "sidecar.json"
        if not p.exists():
            return {}
        return json.loads(p.read_text())

    @staticmethod
    def _check_protein_names(model, query_adata) -> None:
        """totalVI only: the query's protein channels must match the
        reference's exactly (names + order). scvi-tools' registry re-application
        is lenient about obs categories but the ADT var space must be identical.

        scvi-tools 1.5.3 registry layout (verified against installed source):
        ``model.registry["field_registries"]["proteins"]["state_registry"]
        ["column_names"]`` — the channel names as registered at setup."""
        fr = model.registry.get("field_registries", {})
        field = fr.get("proteins")
        if field is None:
            raise ValueError("totalVI reference registry has no protein field; "
                             "cannot verify the query ADT channels")
        sreg = field.get("state_registry", {})
        ref_pro = [str(c) for c in sreg.get("column_names", [])]
        if not ref_pro:
            raise ValueError("totalVI reference registry protein state_registry "
                             "has no column_names; cannot verify the query ADT channels")
        q_pro = [str(c) for c in query_adata.obsm["protein"].columns]
        if q_pro != ref_pro:
            mismatch = next((a for a, b in zip(q_pro, ref_pro) if a != b), None)
            raise ValueError(
                f"protein channel mismatch: query has {len(q_pro)} channels, "
                f"reference has {len(ref_pro)}; first differing channel: {mismatch}"
            )

    def _extend_source_categories(self, target) -> None:
        """Teach the live source registry about categorical categories present
        in ``target`` but unknown to it — the ``extend_categories=True``
        semantics of ``setup_anndata``/``load_query_data``, applied in place.

        scvi-tools 1.5.3 validates every query object against the source
        registry's categorical mapping and raises ``ValueError: Category X not
        found in source registry`` on unseen values. The transfer path avoids
        this (``load_query_data`` re-runs setup with ``extend_categories=True``);
        the inference path (``get_latent_representation`` →
        ``_validate_anndata`` → ``transfer_fields``) does NOT — so a query
        carrying donors the reference never saw raises. The transfer harness
        embeds held-out test donors as a separate query object
        (``scripts/run_transfer.py``), so :meth:`embed` extends the source
        registry's categorical mappings here before validation.

        Semantics note (verified in 1.5.3, pinned in
        ``tests/test_models_vi_transfer.py``): with the default
        ``encode_covariates=False`` the encoder ignores batch codes entirely —
        z is batch-invariant (max|Δz| = 0.0 across donor labels) — so this
        extension affects validation only, not the latent. It keeps the
        registry honest for any configuration that does consume batch codes.
        """
        mgr = self._model.adata_manager
        field_registries = mgr._registry["field_registries"]
        for field in mgr.fields:
            # default fields (e.g. the labels field) auto-create their obs
            # column on any target and never raise; only non-default
            # categorical fields (batch, covariates) can reject categories
            if getattr(field, "is_default", True):
                continue
            mapping_key = getattr(field, "CATEGORICAL_MAPPING_KEY", None)
            if mapping_key is None:
                continue
            entry = field_registries.get(field.registry_key)
            if not isinstance(entry, dict):
                continue
            state_registry = entry.get("state_registry")
            if not isinstance(state_registry, dict) or mapping_key not in state_registry:
                continue
            # the field's own extension logic (the same call the
            # load_query_data setup re-run makes): validates the target's
            # column, appends the missing categories, returns the new state
            # registry. Write the extended mapping back in place so the
            # model's manager validates the target on the next pass.
            new_state_registry = field.transfer_field(
                state_registry, target, extend_categories=True
            )
            state_registry[mapping_key] = new_state_registry[mapping_key]

    def pretrain(self, adata, out_dir, batch_key: Optional[str] = None,
                 gene_set: Optional[Sequence] = None, max_epochs: int = 100,
                 lr: Optional[float] = None, device: Optional[str] = None,
                 train_size: float = 1.0) -> str:
        """Fit from scratch on a pretraining corpus and persist the reference.

        ``adata`` — AnnData with raw counts in ``.X`` (Ensembl-keyed var_names);
        totalVI additionally requires ADT in ``obsm['protein']`` (same layout as
        :meth:`fit`). ``batch_key`` — obs column for batch correction (the plan
        uses ``"donor_id"``); **ignored for the multimodal (totalVI) modality**
        (assistant decision 2026-12-11, user-confirmed: totalVI is
        batch-invariant — see the note in the body and docs/WRITUP.md).
        ``gene_set`` — optional named gene
        restriction (the G1/G3 design of the plan, §3); the corpus is subset to
        it.

        Persists ``ModelCls.save(out_dir, save_anndata=False)`` plus a
        ``sidecar.json`` recipe record (n_obs, var_names, batch categories,
        device, seed, versions, full train recipe) and returns ``out_dir``.
        """
        import torch

        scvi = _require_scvi()
        self._set_seeds()
        sub, gene_record = self._subset_genes(adata, gene_set) if gene_set is not None else (adata.copy(), None)

        # Assistant decision 2026-12-11, user-confirmed (docs/WRITUP.md
        # "totalVI is batch-invariant"): totalVI's latent must never consume
        # donor batch codes, matching scVI's encode_covariates=False, so the scVI-vs-totalVI
        # gap isolates the modality effect (RNA vs RNA+ADT) rather than batch
        # handling. Donor batch correction is also inherently unavailable for the
        # held-out test donors the harness embeds (the reference never saw them,
        # so there are no learned per-donor parameters). Enforced here: batch_key
        # is ignored for the multimodal modality (recorded as None in the
        # sidecar). scVI (rna) keeps batch_key — it is a validation-layer no-op
        # for the latent (encode_covariates=False) but exercises the registry
        # extension the transfer tests pin.
        if self.modality == "multimodal":
            batch_key = None
        setup_kwargs = {}
        if batch_key is not None:
            setup_kwargs["batch_key"] = batch_key
        if self.modality == "rna":
            scvi.model.SCVI.setup_anndata(sub, **setup_kwargs)
            model = scvi.model.SCVI(
                sub, n_latent=self.n_latent, dispersion="gene", gene_likelihood="zinb",
            )
        else:
            if "protein" not in sub.obsm:
                raise ValueError("totalVI (multimodal) pretrain requires ADT in adata.obsm['protein']")
            setup_kwargs["protein_expression_obsm_key"] = "protein"
            scvi.model.TOTALVI.setup_anndata(sub, **setup_kwargs)
            model = scvi.model.TOTALVI(
                sub, n_latent=self.n_latent,
                gene_dispersion="gene", protein_dispersion="protein",
                gene_likelihood="nb",
            )

        dev = device or self.device
        train_kwargs = dict(
            max_epochs=max_epochs,
            accelerator=dev,
            # plan defaults (1.5.3): scVI batch 128, totalVI batch 256
            batch_size=128 if self.modality == "rna" else 256,
            train_size=train_size,
            validation_size=0.0 if train_size >= 1.0 else None,
            shuffle_set_split=False,
            early_stopping=False,
        )
        if self.modality == "rna":
            if lr is not None:
                # 1.5.3: the generic train() has no `lr` kwarg — it belongs to
                # the TrainingPlan (plan_kwargs). Passing it to train() would
                # leak into Lightning's Trainer and raise.
                train_kwargs["plan_kwargs"] = {"lr": lr}
        else:
            if lr is not None:
                train_kwargs["lr"] = lr  # TOTALVI.train has an explicit lr param
            # Verified P0 finding (AGENTS §3b, WRITUP resolved section): with
            # this scheduler on, train(train_size=1.0) crashes on TOTALVI.
            train_kwargs["reduce_lr_on_plateau"] = False
        model.train(**train_kwargs)

        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        model.save(str(out), overwrite=True, save_anndata=False)
        sidecar = {
            "model": "SCVI" if self.modality == "rna" else "TOTALVI",
            "modality": self.modality,
            "n_latent": self.n_latent,
            "n_obs": sub.n_obs,
            "n_vars": sub.n_vars,
            "var_names": [str(g) for g in sub.var_names],
            "batch_key": batch_key,
            "n_batch_categories": int(sub.obs[batch_key].nunique()) if batch_key else 0,
            "device": dev,
            "seed": self.seed,
            "versions": {"scvi_tools": scvi.__version__, "torch": torch.__version__},
            "recipe": {**train_kwargs,
                        "lr_effective": lr if lr is not None
                        else (1e-3 if self.modality == "rna" else 4e-3)},
            "gene_set_record": gene_record,
        }
        (out / "sidecar.json").write_text(json.dumps(sidecar, indent=2))

        self._model = model
        self._adata = sub
        self._fitted = True
        self._reference_dir = str(out)
        self._gene_alignment = gene_record
        return str(out)

    def finetune(self, query_adata, reference_dir, variant: str = "f1",
                 max_epochs: int = 100, lr: Optional[float] = None,
                 batch_size: Optional[int] = None,
                 device: Optional[str] = None) -> "VIAdapter":
        """scArches-style fine-tune of a persisted reference on ``query_adata``.

        ``query_adata`` — AnnData in the reference layout: RNA in ``.X``
        (Ensembl-keyed; will be aligned to the reference gene space via
        ``prepare_query_anndata`` — zero-padded + reordered, with the record
        kept in :attr:`gene_alignment`); totalVI needs ADT in ``obsm['protein']``
        (channels must match the reference exactly) and the batch obs column
        under the reference's name.

        ``variant`` — one of ``TRANSFER_VARIANTS``: ``f0`` frozen probe (no
        training), ``f1`` partial, ``f1b`` partial + BN adapt, ``f2`` full.
        ``lr``/``batch_size`` default to the reference sidecar's (pretrain lr /
        10; pretrain batch size) — the plan's single no-search recipe (§4.2).

        After ``f0``/``f1``/``f1b``/``f2`` the adapter's :meth:`embed` runs on
        the aligned query; the per-row gene-alignment record is available as
        :attr:`gene_alignment` for the results JSON.
        """
        if variant not in self.TRANSFER_VARIANTS:
            raise ValueError(f"variant must be one of {self.TRANSFER_VARIANTS}")
        scvi = _require_scvi()
        self._set_seeds()
        cls = self._model_cls(scvi)
        reference_dir = str(reference_dir)

        ref_names = cls.prepare_query_anndata(
            query_adata, reference_model=reference_dir, return_reference_var_names=True
        )
        rec = align_gene_space(query_adata.var_names, ref_names)
        self._gene_alignment = rec
        if rec["ratio_of_reference"] < 0.8:
            warnings.warn(
                f"query carries only {rec['ratio_of_reference']:.1%} of the "
                f"{rec['n_reference']} reference genes; {rec['n_zero_padded']} "
                "reference genes will be zero columns in the aligned query "
                "(mirrors scvi-tools MIN_VAR_NAME_RATIO=0.8 warning)",
                UserWarning,
            )
        # prepare_query_anndata mutates its argument (var re-ordering is
        # in-place even with inplace=False) and returns the same object when
        # no padding was needed; copy first so the caller's AnnData is never
        # touched (queries are small: <= ~2k cells, so this is cheap).
        q = query_adata.copy()
        q = cls.prepare_query_anndata(q, reference_model=reference_dir, inplace=False)

        load_kwargs = dict(accelerator=device or self.device)
        if variant == "f2":
            load_kwargs["unfrozen"] = True
        else:
            load_kwargs.update(
                unfrozen=False,
                freeze_expression=True,
                freeze_decoder_first_layer=True,
                freeze_batchnorm_encoder=(variant != "f1b"),
                freeze_dropout=True,  # deterministic fine-tuning (AGENTS §1/§4)
            )
        model = cls.load_query_data(adata=q, reference_model=reference_dir, **load_kwargs)

        # load_query_data sets is_trained_ = False, and
        # get_latent_representation() raises RuntimeError on "untrained"
        # models (verified in 1.5.3 — blocks the f0 load-only probe). The
        # loaded weights ARE the trained reference's (only train-mode flags
        # differ), so mark the model trained via the public property.
        model.is_trained = True

        if self.modality == "multimodal":
            # Check the ORIGINAL query: prepare_query_anndata does not touch
            # the protein obsm, so the channels must already match the
            # reference's exactly (same names, same order).
            self._check_protein_names(model, query_adata)

        if variant != "f0":
            recipe = self._read_sidecar(reference_dir).get("recipe", {})
            if lr is None:
                lr = recipe.get("lr_effective", 1e-3 if self.modality == "rna" else 4e-3) / 10
            if batch_size is None:
                batch_size = recipe.get("batch_size", 128 if self.modality == "rna" else 256)
            train_kwargs = dict(
                max_epochs=max_epochs, batch_size=batch_size,
                accelerator=device or self.device,
                train_size=1.0, validation_size=0.0,
                shuffle_set_split=False, early_stopping=False,
            )
            if self.modality == "rna":
                # 1.5.3: the generic train() has no `lr` kwarg — it belongs to
                # the TrainingPlan (plan_kwargs).
                train_kwargs["plan_kwargs"] = {"lr": lr}
            else:
                train_kwargs["lr"] = lr  # TOTALVI.train has an explicit lr param
                train_kwargs["reduce_lr_on_plateau"] = False
            model.train(**train_kwargs)

        self._model = model
        self._adata = q
        self._fitted = True
        self._reference_dir = reference_dir
        return self

    @property
    def gene_alignment(self) -> Optional[dict]:
        """The :func:`align_gene_space` record for the last query (None for
        from-scratch fits). The transfer harness persists it per row."""
        return self._gene_alignment

    @property
    def latent_dim(self) -> int:
        return self.n_latent