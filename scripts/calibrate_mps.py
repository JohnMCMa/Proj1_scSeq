#!/usr/bin/env python3
"""MPS calibration for the fine-tuning plan (docs/FINETUNE_PLAN.md §7, phase P0).

Why this exists: the §7 budget extrapolates per-epoch wall time from the
1,565-cell headline run (400 epochs: scVI 24.9 s, totalVI 85.2 s) to the
355k/462k-cell pretraining corpora. Phase P0 requires an empirical check on
a 5,000-cell slice of each corpus before the overnight run, plus a smoke test
of the val-free training recipe (`train_size=1.0`) used by the pretrain
recipe.

What it measures, per slice:
  * seconds/epoch, first (MPS warmup) and steady-state (median, excl. first)
  * peak RSS (process)
  * extrapolated 100-epoch wall time at full corpus size (linear in cells)
  * that `train_size=1.0, validation_size=0.0` trains without error

Slices: seeded (project SEED 20200208), random cell sample; all genes kept
(so this calibrates the G3 / full-gene references; the 191-gene G1 fit is
measured as a second, cheap variant). For Hao, the slice is subsampled from
the curated merged object and re-arranged into the G1+ADT reference space
(191 panel genes from the committed CI fixture + all 228 ADT channels) — the
exact space of the totalVI references (R8–R10).

Usage (`.venv-ml`):
    .venv-ml/bin/python scripts/calibrate_mps.py [--epochs 5] [--cells 5000]

Output: results/calibration_mps.json (gitignored; numbers transcribed into
docs/FINETUNE_PLAN.md §7). Run in `.venv-ml` (torch); no scseqfm code needed
beyond the SEED constant.
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from scseqfm.config import SEED  # noqa: E402


def _rss_mb() -> float:
    """Peak RSS of this process in MB (macOS: ru_maxrss is bytes; Linux: KB)."""
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return raw / 1e6 if sys.platform == "darwin" else raw / 1024


def _slice(path: str, n: int, seed: int, keep_obs: list[str]) -> "object":
    """Seeded random cell slice of an h5ad (all genes), light obs kept."""
    import anndata as ad

    a = ad.read_h5ad(path, backed="r")
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(a.n_obs, size=min(n, a.n_obs), replace=False))
    sub = a[idx]
    out = ad.AnnData(X=sub.X, obs=sub.obs[keep_obs].copy(), var=sub.var)
    a.file.close()
    return out


def _time_epochs(model, epochs: int, device: str, train_size: float,
                 totalvi: bool = False) -> dict:
    """Train `epochs` epochs; return per-epoch times (first separated)."""
    from lightning.pytorch import Callback

    class _Timer(Callback):
        def __init__(self) -> None:
            self._t0 = None
            self.eps: list[float] = []

        def on_train_epoch_start(self, trainer, pl_module) -> None:
            self._t0 = time.time()

        def on_train_epoch_end(self, trainer, pl_module) -> None:
            if self._t0 is not None:
                self.eps.append(time.time() - self._t0)
                self._t0 = None

    # TOTALVI.train has extra scheduler params (defaults ON) that must be
    # disabled for the project recipe; SCVI.train has no such parameters.
    extra = {"reduce_lr_on_plateau": False} if totalvi else {}
    timer = _Timer()
    model.train(
        max_epochs=epochs,
        accelerator=device,
        train_size=train_size,
        validation_size=0.0 if train_size >= 1.0 else None,
        shuffle_set_split=False,
        early_stopping=False,
        callbacks=[timer],
        **extra,
    )
    eps = timer.eps
    steady = eps[1:] if len(eps) > 1 else eps
    return {
        "first_epoch_s": round(eps[0], 3) if eps else None,
        "steady_s_per_epoch": round(float(np.median(steady)), 4) if steady else None,
        "n_epochs_timed": len(eps),
    }


def _fit_times(factory, epochs: int, device: str, totalvi: bool = False) -> tuple[dict, bool]:
    """Time a fit. Try the val-free recipe (train_size=1.0) first; if the model
    class rejects it (TOTALVI does — its train path requires a validation
    loader), record the error and re-run with the baseline-parity recipe
    (train_size=0.9, the split VIAdapter.fit / the headline from-scratch runs
    use). Returns (row_dict, train_size_1_0_works)."""
    t0 = time.time()
    model = factory()
    try:
        times = _time_epochs(model, epochs, device, train_size=1.0, totalvi=totalvi)
        ok = True
    except Exception as exc:  # noqa: BLE001 - the failure IS the P0 finding
        times = {"error": f"{type(exc).__name__}: {exc}"}
        ok = False
        model = factory()
        times = _time_epochs(model, epochs, device, train_size=0.9, totalvi=totalvi)
        times["fallback_train_size"] = 0.9
    times["wall_s"] = round(time.time() - t0, 1)
    times["rss_peak_mb"] = round(_rss_mb(), 1)
    return times, ok


def _scvi_fit(sub, device: str, epochs: int, genes=None, batch_key: str = "donor_id") -> dict:
    import scvi

    if genes is not None:
        keep = [g for g in genes if g in set(map(str, sub.var_names))]
        sub = sub[:, keep].copy()

    def factory():
        scvi.model.SCVI.setup_anndata(sub, batch_key=batch_key)
        return scvi.model.SCVI(sub, n_latent=10, dispersion="gene", gene_likelihood="zinb")

    times, ok = _fit_times(factory, epochs, device)
    return {
        "model": "scVI",
        "n_obs": sub.n_obs,
        "n_genes": sub.n_vars,
        "device": device,
        "train_size_1_0_works": ok,
        **times,
    }


def _totalvi_fit(sub, panel_genes, device: str, epochs: int) -> dict:
    """Sub = curated Hao merged slice (RNA|ADT in X, var['modality'])."""
    import anndata as ad
    import pandas as pd
    import scvi

    mod = sub.var["modality"].astype(str).to_numpy()
    rna_all = [str(g) for g in sub.var_names[mod == "rna"]]
    rna = [g for g in panel_genes if g in set(rna_all)]
    X = sub.X
    a = ad.AnnData(X=X[:, mod == "rna"].toarray() if hasattr(X[:, mod == "rna"], "toarray") else np.asarray(X[:, mod == "rna"]))
    a.var_names = rna_all
    a.obs = sub.obs.copy()
    a.obsm["protein"] = pd.DataFrame(
        X[:, mod == "adt"].toarray() if hasattr(X[:, mod == "adt"], "toarray") else np.asarray(X[:, mod == "adt"]),
        index=a.obs_names,
    )
    a = a[:, rna].copy()  # G1 space: the 191 panel genes

    def factory():
        scvi.model.TOTALVI.setup_anndata(a, protein_expression_obsm_key="protein", batch_key="donor_id")
        return scvi.model.TOTALVI(
            a, n_latent=10, gene_dispersion="gene", protein_dispersion="protein", gene_likelihood="nb"
        )

    times, ok = _fit_times(factory, epochs, device, totalvi=True)
    return {
        "model": "totalVI",
        "n_obs": a.n_obs,
        "n_genes": a.n_vars,
        "n_proteins": a.obsm["protein"].shape[1],
        "device": device,
        "train_size_1_0_works": ok,
        **times,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--cells", type=int, default=5000)
    ap.add_argument("--out", default=str(ROOT / "results/calibration_mps.json"))
    args = ap.parse_args()

    import torch

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    torch.manual_seed(SEED)

    # Panel (G1) = the 191 RNA genes of the committed CI fixture (var order is
    # [228 ADT, 191 RNA] in that object).
    import anndata as ad

    gold = ad.read_h5ad(ROOT / "tests/golden/hao_subset_ci.h5ad")
    gmod = gold.var["modality"].astype(str)
    panel = [str(g) for g in gold.var_names[gmod == "rna"]]

    out_path = ROOT / "data/curated"
    jobs = []
    rows = []

    # --- scVI references: G3 (full genes) and G1 (191 panel) per corpus ---
    for name, path in [
        ("eryilmaz", str(out_path / "cellxgene_eryilmaz_vaccine_pbmc.h5ad")),
        ("indonesia", str(out_path / "cellxgene_indonesia_pbmc.h5ad")),
    ]:
        sub = _slice(path, args.cells, SEED, keep_obs=["donor_id"])
        print(f"\n== {name}: {sub.n_obs} cells x {sub.n_vars} genes, "
              f"{sub.obs['donor_id'].nunique()} donors (sliced) -> scVI G3")
        r = _scvi_fit(sub, device, args.epochs, genes=None)
        r["corpus"] = name
        rows.append(r)
        print(json.dumps(r))
        sub = _slice(path, args.cells, SEED, keep_obs=["donor_id"])
        r1 = _scvi_fit(sub, device, args.epochs, genes=panel)
        r1["corpus"] = name
        r1["gene_space"] = "G1 (191 panel)"
        rows.append(r1)
        print(json.dumps(r1))

    # --- totalVI reference: Hao merged, G1 + 228 ADT ---
    sub = _slice(
        str(out_path / "hao2021_pbmc_multimodal.h5ad"),
        args.cells, SEED, keep_obs=["donor_id", "celltype.l1"],
    )
    print(f"\n== hao: {sub.n_obs} cells x {sub.n_vars} vars -> totalVI G1+ADT")
    r = _totalvi_fit(sub, panel, device, args.epochs)
    r["corpus"] = "hao (merged)"
    rows.append(r)
    print(json.dumps(r))

    # --- extrapolations to the full-corpus 100-epoch pretrain budget ---
    full = {"eryilmaz": 354958, "indonesia": 462034, "hao (merged)": 161764}
    for r in rows:
        steady = r.get("steady_s_per_epoch")
        if steady:
            scale = full[r["corpus"]] / r["n_obs"]
            r["extrapolated_100ep_s"] = round(steady * scale * 100, 0)
            r["extrapolated_100ep_h"] = round(steady * scale * 100 / 3600, 2)

    payload = {
        "seed": SEED,
        "torch": torch.__version__,
        "scvi_tools": __import__("scvi").__version__,
        "device": device,
        "epochs_timed": args.epochs,
        "cells_per_slice": args.cells,
        "headline_basis": "extrapolation cross-checked against the committed "
                          "5-seed run (400 ep @1,565 cells: scVI 24.9 s, totalVI 85.2 s)",
        "rows": rows,
    }
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, indent=2))
    print(f"\nwrote {p}")


if __name__ == "__main__":
    main()
