#!/usr/bin/env python3
"""Transfer-learning evaluation driver (docs/FINETUNE_PLAN.md §6/§8).

Runs the plan's row matrix (R0a-R12) end to end:

  references (pretrained once, saved under models/refs/) ->
  per-seed donor-split fine-tunes (or frozen probes) ->
  latent extraction -> LogReg on train-donor latents ->
  headline metrics (macro-F1 / rare recall / ECE / Brier) on held-out donors.

It mirrors scripts/run_evaluation.py exactly (same donor_split, same
LogRegClassifier, same metrics) so every row lands in the SAME table as the
0.827 / 0.924 headline controls. Cross-corpus rows R11/R12 evaluate on the
committed golden fixtures (tests/golden/cellxgene_*_subset_ci.h5ad).

Run config ("Balanced", user-approved 2026-12-10 — recorded in the output
JSON): G3 references at 50 epochs, R10 per-seed strict references at 50
epochs, all other references at the plan's 100-epoch default. Estimated
~4.0 h on MPS.

Usage (run in .venv-ml; NOT from the AI coding session — it trains models):

  # 1. pre-flight (lightweight; no torch training; safe to run anywhere)
  ./.venv/bin/python scripts/run_transfer.py --dry-run

  # 2. smoke test of the whole flow (CPU, tiny; ~30 min) — or just
  #    `--rows R0a --seeds 1` for a 2–5 min one-row smoke
  ./.venv-ml/bin/python scripts/run_transfer.py --rows all --seeds 1 --device cpu --slice 300 --out results/transfer_smoke.json

  # 3. the real overnight run (MPS; resumable — re-run the same command after
  #    a crash/interruption; completed rows and references are skipped)
  ./.venv-ml/bin/python scripts/run_transfer.py --rows all --seeds 5 --device mps

  # subsets: --rows R0a,R1,R6,R7   --force re-runs completed rows
  # reference epoch overrides: --g3-epochs 100 --strict-epochs 100 (plan defaults)

Outputs:
  results/transfer.json   — config, references, per-row per-seed metrics
                            (gitignored; incremental + crash-safe)
  models/refs/*           — reference model dirs + sidecar.json (gitignored)
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from scseqfm.config import SEED  # noqa: E402
from scseqfm.models.vi import VIAdapter, align_gene_space  # noqa: E402
from scseqfm.splits import donor_split  # noqa: E402
from run_evaluation import LogRegClassifier, evaluate_classifier, _to_dense  # noqa: E402

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
H5AD = {
    "golden": ROOT / "tests/golden/hao_subset_ci.h5ad",
    "hao_full": ROOT / "data/curated/hao2021_rna_cellxgene.h5ad",
    "hao_merged": ROOT / "data/curated/hao2021_pbmc_multimodal.h5ad",
    "ery": ROOT / "data/curated/cellxgene_eryilmaz_vaccine_pbmc.h5ad",
    "ind": ROOT / "data/curated/cellxgene_indonesia_pbmc.h5ad",
    "fix_ery": ROOT / "tests/golden/cellxgene_eryilmaz_subset_ci.h5ad",
    "fix_ind": ROOT / "tests/golden/cellxgene_indonesia_subset_ci.h5ad",
}
REFS_DIR = ROOT / "models" / "refs"

# --------------------------------------------------------------------------- #
# Reference + row specs (plan §6)
# --------------------------------------------------------------------------- #
REFERENCES = {
    "scvi_eryilmaz_g1": dict(model="scvi", corpus="ery", space="g1"),
    "scvi_indonesia_g1": dict(model="scvi", corpus="ind", space="g1"),
    "scvi_eryilmaz_g3": dict(model="scvi", corpus="ery", space="g3"),
    "scvi_indonesia_g3": dict(model="scvi", corpus="ind", space="g3"),
    "totalvi_hao_all": dict(model="totalvi", corpus="hao_merged", space="g1"),
}
# Vocabulary boundary: the row matrix and REFERENCES speak the scvi-tools model
# class names ("scvi"/"totalvi"); VIAdapter validates its own modality
# vocabulary ("rna"/"multimodal", see src/scseqfm/models/vi.py __init__). Map
# exactly once, at every VIAdapter construction — never pass a row-model string
# through as the adapter modality (2026-12-11 smoke crash; WRITUP failure log).
MODALITY_OF = {"scvi": "rna", "totalvi": "multimodal"}
# R10 strict references (totalVI, Hao minus that seed's 2 test donors) are
# named totalvi_hao_strict_<donor1>_<donor2> and built on demand.


@dataclass(frozen=True)
class Row:
    row: str
    model: str                      # "scvi" | "totalvi"
    ref: Optional[str]              # reference name (None = from scratch)
    variant: Optional[str]          # "f0" | "f1" | "f1b" | "f2" (None = from scratch)
    target: str                     # "golden" | "hao_full" | "fix_ery" | "fix_ind"
    note: str = ""


ROWS = [
    Row("R0a", "scvi", None, None, "golden", "from-scratch control (expect ~0.827)"),
    Row("R0b", "totalvi", None, None, "golden", "from-scratch control (expect ~0.924)"),
    Row("R1", "scvi", "scvi_eryilmaz_g1", "f0", "golden"),
    Row("R2", "scvi", "scvi_eryilmaz_g1", "f1", "golden"),
    Row("R3", "scvi", "scvi_eryilmaz_g1", "f1b", "golden"),
    Row("R4", "scvi", "scvi_eryilmaz_g1", "f2", "golden"),
    Row("R5", "scvi", "scvi_indonesia_g1", "f2", "golden", "5' chemistry ablation"),
    Row("R6", "scvi", "scvi_eryilmaz_g3", "f0", "hao_full", "zero-shot, zero-padded to G3"),
    Row("R7", "scvi", "scvi_indonesia_g3", "f0", "hao_full", "zero-shot, zero-padded to G3"),
    Row("R8", "totalvi", "totalvi_hao_all", "f1", "golden"),
    Row("R9", "totalvi", "totalvi_hao_all", "f2", "golden"),
    Row("R10", "totalvi", "totalvi_hao_strict", "f2", "golden", "per-seed strict 6-donor refs"),
    Row("R11", "scvi", "scvi_eryilmaz_g3", "f2", "fix_ind", "cross-corpus"),
    Row("R12", "scvi", "scvi_indonesia_g3", "f2", "fix_ery", "cross-corpus"),
]

# Balanced config (user-approved 2026-12-10; overrides plan §7 100-ep defaults)
BALANCED = dict(g3_epochs=50, strict_epochs=50, default_epochs=100, ft_epochs=100)


def log(msg: str):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


# --------------------------------------------------------------------------- #
# Config / state
# --------------------------------------------------------------------------- #
@dataclass
class RunConfig:
    rows: list
    seeds: int
    device: str
    out: Path
    force: bool
    slice: int = 0                    # 0 = full; else cap rows/cells for smoke runs
    g3_epochs: int = BALANCED["g3_epochs"]
    strict_epochs: int = BALANCED["strict_epochs"]
    default_epochs: int = BALANCED["default_epochs"]
    ft_epochs: int = BALANCED["ft_epochs"]

    @property
    def balanced(self) -> bool:
        return (self.g3_epochs, self.strict_epochs, self.default_epochs) == (
            BALANCED["g3_epochs"], BALANCED["strict_epochs"], BALANCED["default_epochs"])


def resolve_device(requested: str, allow_unresolved: bool = False) -> str:
    """'auto' -> 'mps' when available, else 'cpu'. The torch import is lazy so
    the dry run works in the torch-less 3.9 test venv."""
    if requested != "auto":
        return requested
    try:
        import torch
    except ImportError:
        if allow_unresolved:
            return "auto"
        raise SystemExit("--device auto needs torch (run in .venv-ml, or pass "
                         "--device mps/cpu explicitly for the dry run)")
    if torch.backends.mps.is_available():
        return "mps"
    log("MPS unavailable — falling back to CPU (results will be labelled cpu)")
    return "cpu"


def load_state(out: Path) -> dict:
    if out.exists():
        return json.loads(out.read_text())
    return {"config": None, "references": {}, "rows": []}


def save_state(state: dict, out: Path):
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(json.dumps(state, indent=2))
    os.replace(tmp, out)  # crash-safe


def row_record(state: dict, row_id: str) -> dict:
    for r in state["rows"]:
        if r["row"] == row_id:
            return r
    return None


def seed_done(rec: dict, seed: int) -> bool:
    return any(s.get("seed") == seed and "macro_f1" in s for s in rec.get("seeds", []))


# --------------------------------------------------------------------------- #
# Data loading
# --------------------------------------------------------------------------- #
def g1_genes() -> list:
    """The 191-gene task space: the antibody-target RNA genes of the golden
    fixture (the committed artifact that defines G1)."""
    import anndata as ad
    a = ad.read_h5ad(str(H5AD["golden"]))
    names = [str(v) for v in a.var_names]
    mod = a.var["modality"].astype(str)
    return [n for n, m in zip(names, mod) if m == "rna"]


def load_target(name: str, n_rows: int = 0) -> dict:
    """Load an eval target. Returns a dict with adata (query layout), labels,
    donors, obs_names, and (for hao_full) sparse X. n_rows>0 slices for smoke."""
    import anndata as ad
    import pandas as pd

    a = ad.read_h5ad(str(H5AD[name]))
    if n_rows and a.n_obs > n_rows:
        a = a[:n_rows].copy()
    if name == "golden":
        mod = a.var["modality"].astype(str).to_numpy()
        rna_idx, adt_idx = np.where(mod == "rna")[0], np.where(mod == "adt")[0]
        X = a.X
        X = X.toarray() if hasattr(X, "toarray") else np.asarray(X)
        return dict(
            name=name, rna=X[:, rna_idx], adt=X[:, adt_idx],
            rna_names=[str(v) for v in a.var_names[rna_idx]],
            adt_names=[str(v) for v in a.var_names[adt_idx]],
            y=np.asarray(a.obs["celltype.l1"].astype(str)),
            donors=np.asarray(a.obs["donor_id"].astype(str)),
            obs_names=np.asarray(a.obs_names.astype(str)),
        )
    # rna-only targets: hao_full / fix_ery / fix_ind
    return dict(
        name=name,
        rna=a.X,  # sparse or dense counts; Ensembl-keyed
        adt=None,
        rna_names=[str(v) for v in a.var_names],
        adt_names=[],
        y=np.asarray(a.obs["celltype.l1"].astype(str)),
        donors=np.asarray(a.obs["donor_id"].astype(str)),
        obs_names=np.asarray(a.obs_names.astype(str)),
        adata=a,  # kept for release by the caller
    )


def load_corpus(name: str, n_rows: int = 0) -> "object":
    """Load a pretraining corpus (ery/ind/hao_merged) with raw counts in X and
    donor_id in obs; the hao merged corpus additionally gets ADT in
    obsm['protein'] (the totalVI reference layout)."""
    import anndata as ad

    if name == "hao_merged":
        return _merge_hao(n_rows=n_rows)
    a = ad.read_h5ad(str(H5AD[name]))
    if n_rows and a.n_obs > n_rows:
        a = a[:n_rows].copy()
    if "donor_id" not in a.obs.columns:
        raise RuntimeError(f"{name}: corpus obs has no donor_id (batch key)")
    return a


def _merge_hao(n_rows: int = 0) -> "object":
    """All-Hao totalVI reference object: RNA (X) + 228 ADT (obsm), donor batch."""
    import anndata as ad
    import pandas as pd
    from scipy import sparse

    a = ad.read_h5ad(str(H5AD["hao_merged"]))
    if n_rows and a.n_obs > n_rows:
        a = a[:n_rows].copy()
    mod = a.var["modality"].astype(str).to_numpy()
    X = a.X
    X = X.toarray() if hasattr(X, "toarray") else np.asarray(X)
    pro = pd.DataFrame(
        np.asarray(X[:, mod == "adt"], dtype=np.float32),
        index=np.asarray(a.obs_names.astype(str)),
        columns=[str(v) for v in a.var_names[mod == "adt"]],
    )
    out = ad.AnnData(X=np.asarray(X[:, mod == "rna"], dtype=np.float32))
    out.var_names = [str(v) for v in a.var_names[mod == "rna"]]
    out.obs_names = np.asarray(a.obs_names.astype(str))
    out.obs = pd.DataFrame(index=out.obs_names)
    out.obs["donor_id"] = np.asarray(a.obs["donor_id"].astype(str))
    out.obsm["protein"] = pro
    del a, X
    gc.collect()
    return out


def release(*objs):
    for o in objs:
        del o
    gc.collect()
    try:
        import torch
        if torch.backends.mps.is_available():
            torch.backends.mps.empty_cache()
    except Exception:
        pass


# --------------------------------------------------------------------------- #
# Queries and references
# --------------------------------------------------------------------------- #
def build_query_adata(model: str, tgt: dict, donor_subset: Optional[np.ndarray] = None):
    """Query-layout AnnData for a target (raw counts; totalVI + protein obsm).
    ``donor_subset`` = boolean row mask (for the per-seed fine-tune subset)."""
    import anndata as ad
    import pandas as pd
    from scipy import sparse

    if donor_subset is not None:
        rna = tgt["rna"][donor_subset] if not sparse.issparse(tgt["rna"]) else tgt["rna"][donor_subset]
        obs_names = tgt["obs_names"][donor_subset]
    else:
        rna = tgt["rna"]
        obs_names = tgt["obs_names"]
    X = sparse.csr_matrix(np.asarray(rna, dtype=np.float32)) if not sparse.issparse(rna) else rna
    a = ad.AnnData(X=X)
    a.var_names = [str(v) for v in tgt["rna_names"]]
    a.obs_names = np.asarray(obs_names.astype(str))
    a.obs = pd.DataFrame(index=a.obs_names)
    a.obs["donor_id"] = tgt["donors"] if donor_subset is None else tgt["donors"][donor_subset]
    if model == "totalvi":
        pro = tgt["adt"]
        if donor_subset is not None:
            pro = pro[donor_subset]
        a.obsm["protein"] = pd.DataFrame(
            np.asarray(pro, dtype=np.float32), index=a.obs_names,
            columns=[str(v) for v in tgt["adt_names"]],
        )
    return a


def ref_dir_for(name: str) -> Path:
    return REFS_DIR / name


def ref_is_current(ref_path: Path, model: str, n_obs: int, n_vars: int,
                   max_epochs: int, device: str) -> bool:
    """True if the persisted reference matches the requested recipe (skip
    rebuild on resume). Any mismatch rebuilds (overwrite=True)."""
    sidecar_path = ref_path / "sidecar.json"
    if not (ref_path / "model.pt").exists() or not sidecar_path.exists():
        return False
    sc = json.loads(sidecar_path.read_text())
    return (
        sc.get("model") == ("SCVI" if model == "scvi" else "TOTALVI")
        and sc.get("n_obs") == n_obs
        and sc.get("n_vars") == n_vars
        and sc.get("recipe", {}).get("max_epochs") == max_epochs
        and sc.get("device") == device
        and sc.get("seed") == SEED
    )


def ref_epochs(name: str, spec: dict, cfg: RunConfig) -> int:
    if name.startswith("totalvi_hao_strict"):
        return cfg.strict_epochs
    return cfg.g3_epochs if spec["space"] == "g3" else cfg.default_epochs


def ensure_reference(name: str, cfg: RunConfig, state: dict, g1: list) -> Path:
    """Build (or verify) a named reference; returns its dir."""
    if name.startswith("totalvi_hao_strict"):
        return ensure_strict_reference(name, cfg, state)
    spec = REFERENCES[name]
    path = ref_dir_for(name)
    epochs = ref_epochs(name, spec, cfg)
    adapter = VIAdapter(modality=MODALITY_OF[spec["model"]], n_latent=10,
                        seed=SEED, device=cfg.device)
    adata = load_corpus(spec["corpus"], n_rows=cfg.slice)
    gene_set = g1 if spec["space"] == "g1" else None
    if ref_is_current(path, spec["model"], adata.n_obs, adata.n_vars, epochs, cfg.device):
        log(f"reference {name}: up to date ({path}) — skipping build")
        release(adata)
        state["references"][name] = state["references"].get(name, {})
        state["references"][name].update(
            {"dir": str(path), "skipped_existing": True, "recipe": _sidecar(path)})
        return path
    t0 = time.time()
    log(f"building reference {name}: {adata.shape} @ {epochs} ep on {cfg.device} "
        f"(gene space: {spec['space']})")
    # batch_key="donor_id" is a no-op for the totalVI (multimodal) rows: the
    # adapter forces totalVI batch-invariant (assistant decision 2026-12-11,
    # user-confirmed; see docs/WRITUP.md), so its latent never consumes donor
    # batch codes — matching
    # scVI. For the scVI rows it is a validation-layer no-op (encode_covariates
    # =False) that exercises the registry extension the transfer tests pin.
    adapter.pretrain(adata, out_dir=str(path), batch_key="donor_id",
                     gene_set=gene_set, max_epochs=epochs, device=cfg.device)
    release(adata)
    dt = time.time() - t0
    log(f"reference {name}: built in {dt/60:.1f} min")
    state["references"][name] = {
        "dir": str(path), "skipped_existing": False, "wall_time_s": round(dt, 1),
        "recipe": _sidecar(path),
    }
    return path


def _sidecar(path: Path) -> dict:
    p = path / "sidecar.json"
    return json.loads(p.read_text()) if p.exists() else {}


def ensure_strict_reference(name: str, cfg: RunConfig, state: dict) -> Path:
    """R10 per-seed reference: totalVI on all-Hao minus the seed's test donors
    (the 6-donor strict variant of plan §4.3)."""
    path = ref_dir_for(name)
    test_donors = name[len("totalvi_hao_strict_"):].split("_")
    merged = load_corpus("hao_merged", n_rows=cfg.slice)
    keep = ~np.isin(merged.obs["donor_id"].astype(str), test_donors)
    # `keep` is already a numpy bool array (np.isin returns ndarray, not Series);
    # anndata accepts a raw boolean mask for row indexing — do NOT call .to_numpy().
    sub = merged[keep].copy()
    epochs = cfg.strict_epochs
    if ref_is_current(path, "totalvi", sub.n_obs, sub.n_vars, epochs, cfg.device):
        log(f"reference {name}: up to date — skipping build")
        release(merged, sub)
        return path
    t0 = time.time()
    adapter = VIAdapter(modality=MODALITY_OF["totalvi"], n_latent=10,
                        seed=SEED, device=cfg.device)
    log(f"building reference {name}: {sub.shape} (donors minus {test_donors}) "
        f"@ {epochs} ep on {cfg.device}")
    adapter.pretrain(sub, out_dir=str(path), batch_key="donor_id",
                     gene_set=None, max_epochs=epochs, device=cfg.device)
    release(merged, sub)
    state["references"][name] = {
        "dir": str(path), "skipped_existing": False,
        "wall_time_s": round(time.time() - t0, 1),
        "recipe": _sidecar(path), "excluded_donors": test_donors,
    }
    log(f"reference {name}: built in {(time.time() - t0)/60:.1f} min")
    return path


def prepared_query(model: str, tgt: dict, ref_path: Path, donor_subset: Optional[np.ndarray] = None):
    """Query AnnData aligned to the reference gene space (zero-padded,
    reordered) — the P1a-verified row-subset/embed pattern."""
    scvi = _require_scvi()
    cls = scvi.model.SCVI if model == "scvi" else scvi.model.TOTALVI
    q = build_query_adata(model, tgt, donor_subset)
    q = cls.prepare_query_anndata(q, reference_model=str(ref_path), inplace=False)
    return q


def _require_scvi():
    from scseqfm.models.vi import _require_scvi as _r
    return _r()


# --------------------------------------------------------------------------- #
# Row execution
# --------------------------------------------------------------------------- #
def _ms(vals: list) -> dict:
    a = np.asarray(vals, dtype=float)
    return {"mean": round(float(a.mean()), 4), "std": round(float(a.std()), 4)} if len(a) > 1 \
        else {"mean": round(float(a[0]), 4)}


def from_scratch_latent(model: str, tgt: dict, cfg: RunConfig) -> np.ndarray:
    """R0a/R0b: VIAdapter.fit on ALL target cells (the headline protocol)."""
    adapter = VIAdapter(modality=MODALITY_OF[model], n_latent=10,
                        seed=SEED, device=cfg.device)
    if model == "scvi":
        adapter.fit(tgt["rna"], var_names=tgt["rna_names"], obs_names=tgt["obs_names"])
    else:
        adapter.fit(tgt["rna"], adt=tgt["adt"], var_names=tgt["rna_names"],
                    obs_names=tgt["obs_names"])
    return adapter.embed()


def run_row(row: Row, cfg: RunConfig, state: dict, tgt: dict, g1: list,
            f0_latents: dict, q_full_cache: dict):
    ref_path = ref_dir_for(row.ref) if row.ref else None
    rec = row_record(state, row.row)
    if rec is None:
        rec = {"row": row.row, "model": row.model, "reference": row.ref,
               "variant": row.variant, "target": row.target, "device": cfg.device,
               "note": row.note, "gene_alignment": None, "seeds": []}
        state["rows"].append(rec)
    if not cfg.force and all(seed_done(rec, SEED + s) for s in range(cfg.seeds)):
        log(f"{row.row}: complete ({len(rec['seeds'])} seeds) — skipping")
        return
    # non-strict references are single: build/verify once (R10's per-seed
    # strict references are resolved inside the loop, per split)
    if row.ref is not None and not row.ref.startswith("totalvi_hao_strict"):
        if not ref_path.exists() or cfg.force:
            ensure_reference(row.ref, cfg, state, g1)

    y, donors = tgt["y"], tgt["donors"]
    for s in range(cfg.seeds):
        seed = SEED + s
        if not cfg.force and seed_done(rec, seed):
            continue
        split = donor_split(donors, test_fraction=0.2, seed=seed)
        train_idx = np.where(split.train)[0]
        test_idx = np.where(split.test)[0]
        # per-seed reference resolution (identity for single refs)
        if row.ref is not None and row.ref.startswith("totalvi_hao_strict"):
            test_donors = sorted(set(donors[split.test]))
            ref_path = ensure_strict_reference(
                "totalvi_hao_strict_" + "_".join(test_donors), cfg, state)
        t0 = time.time()

        if row.variant is None:  # from scratch (R0a/R0b)
            latent = from_scratch_latent(row.model, tgt, cfg)
            latent_train, latent_test = latent[train_idx], latent[test_idx]
            rec["gene_alignment"] = None
        elif row.variant == "f0":  # frozen probe: load reference, no training
            if row.row not in f0_latents:
                adapter = VIAdapter(modality=MODALITY_OF[row.model], n_latent=10,
                                seed=SEED, device=cfg.device)
                adapter.finetune(prepared_query(row.model, tgt, ref_path),
                                 str(ref_path), variant="f0", device=cfg.device)
                f0_latents[row.row] = adapter.embed()
                rec["gene_alignment"] = adapter.gene_alignment
            latent = f0_latents[row.row]
            latent_train, latent_test = latent[train_idx], latent[test_idx]
        else:  # f1 / f1b / f2: per-seed fine-tune on train-donor cells only
            cache_key = str(ref_path)
            if cache_key not in q_full_cache:
                q_full_cache[cache_key] = prepared_query(row.model, tgt, ref_path)
            q_full = q_full_cache[cache_key]
            q_train = q_full[train_idx].copy()
            adapter = VIAdapter(modality=MODALITY_OF[row.model], n_latent=10,
                                seed=SEED, device=cfg.device)
            adapter.finetune(q_train, str(ref_path), variant=row.variant,
                              max_epochs=cfg.ft_epochs, device=cfg.device)
            rec["gene_alignment"] = adapter.gene_alignment
            latent_train = adapter.embed()                       # the loaded train subset
            latent_test = adapter.embed(adata=q_full[test_idx].copy())
            if row.variant == "f1":  # record the F1≡F0 evidence on real data
                sib = f0_latents.get(_f0_sibling(row.row))
                if sib is not None and len(sib) == len(latent_test):
                    rec.setdefault("f1_vs_f0_max_diff",
                                    round(float(np.max(np.abs(latent_test - sib[test_idx]))), 8))

        clf = LogRegClassifier(seed=seed)
        clf.fit(latent_train, y[train_idx])
        y_prob = clf.predict_proba(latent_test)
        m = evaluate_classifier(y[test_idx], y_prob, classes=clf.classes)
        rec["seeds"].append({
            "seed": seed,
            "n_train": int(len(train_idx)), "n_test": int(len(test_idx)),
            "train_donors": int(len(set(donors[train_idx]))),
            "test_donors": int(len(set(donors[test_idx]))),
            **m,
            "wall_time_s": round(time.time() - t0, 1),
        })
        save_state(state, cfg.out)
        f1 = m["macro_f1"]
        log(f"{row.row} seed {seed}: macro-F1 {f1:.4f} rare {m['rare_type_recall']:.4f} "
            f"({len(test_idx)} test cells, {len(set(donors[test_idx]))} donors, "
            f"{rec['seeds'][-1]['wall_time_s']}s)")

    # per-row mean ± std across completed seeds
    vals = {k: [s[k] for s in rec["seeds"] if k in s] for k in
            ("macro_f1", "rare_type_recall", "ece", "brier")}
    rec["mean"] = {k: _ms(v) for k, v in vals.items()}
    save_state(state, cfg.out)
    log(f"{row.row} done: macro-F1 "
        f"{rec['mean']['macro_f1']['mean']:.4f} ± {rec['mean']['macro_f1'].get('std', 0):.4f}")


def _f0_sibling(row_id: str) -> Optional[str]:
    """The f0 row sharing a row's (reference, target) — for F1≡F0 evidence."""
    me = next((r for r in ROWS if r.row == row_id), None)
    if me is None:
        return None
    sib = next((r for r in ROWS
                if r.ref == me.ref and r.target == me.target and r.variant == "f0"), None)
    return sib.row if sib else None


# --------------------------------------------------------------------------- #
# Dry run (lightweight: backed reads + pure gene-space math; no torch)
# --------------------------------------------------------------------------- #
def dry_run(cfg: RunConfig, g1: list):
    import anndata as ad

    log("=== DRY RUN (no training) ===")
    problems = []
    for key, path in H5AD.items():
        ok = path.exists()
        log(f"  input {key:11s} {str(path.relative_to(ROOT)):48s} {'OK' if ok else 'MISSING'}")
        if not ok:
            problems.append(f"{key} missing: {path}")
    for key, path in H5AD.items():
        if not path.exists():
            continue
        a = ad.read_h5ad(str(path), backed="r")
        n, m = a.n_obs, a.n_vars
        a.file.close()
        log(f"            {n} cells x {m} vars")

    log(f"  G1 task space: {len(g1)} genes")
    for rname, spec in REFERENCES.items():
        space = "corpus-full" if spec["space"] == "g3" else f"G1 ({len(g1)} genes)"
        log(f"  reference {rname:22s} {spec['corpus']:11s} {space} "
            f"@ {ref_epochs(rname, spec, cfg)} ep (balanced)" )
    for row in ROWS:
        if row.row not in cfg.rows:
            continue
        tgt_name = {"golden": "golden", "hao_full": "hao_full",
                    "fix_ery": "fix_ery", "fix_ind": "fix_ind"}[row.target]
        p = H5AD[tgt_name]
        if not p.exists():
            continue
        a = ad.read_h5ad(str(p), backed="r")
        var_names = [str(v) for v in a.var_names]
        if "modality" in a.var.columns:  # combined RNA|ADT var (golden subset)
            mod = a.var["modality"].astype(str)
            var_names = [n for n, m in zip(var_names, mod) if m == "rna"]
        q_names = var_names  # RNA var only — gene alignment never touches ADT
        donors = np.asarray(a.obs["donor_id"].astype(str))
        a.file.close()
        if row.ref and not row.ref.startswith("totalvi_hao_strict") and H5AD[REFERENCES[row.ref]["corpus"]].exists():
            b = ad.read_h5ad(str(H5AD[REFERENCES[row.ref]["corpus"]]), backed="r")
            r_names = [str(v) for v in b.var_names]
            b.file.close()
            if REFERENCES[row.ref]["space"] == "g1":
                r_names = [g for g in r_names if g in set(g1)]  # the G1 subset
            try:
                rec = align_gene_space(q_names, r_names)
                al = (f"overlap {rec['ratio_of_reference']:.1%} of ref, "
                      f"{rec['ratio_of_query']:.1%} of query, "
                      f"{rec['n_zero_padded']} zero-padded")
            except ValueError as e:
                al = f"ALIGN FAIL: {e}"
                problems.append(f"{row.row}: {e}")
        else:
            al = "from-scratch / per-seed strict ref"
        log(f"  row {row.row:4s} {row.model:8s} ref={str(row.ref):22s} "
            f"variant={str(row.variant):4s} target={row.target:9s} "
            f"{len(set(donors))} donors | {al}")

    log(f"  rows: {len(cfg.rows)} | seeds: {cfg.seeds} | device: {cfg.device}"
        + (" | SLICED (smoke)" if cfg.slice else ""))
    cal = ROOT / "results" / "calibration_mps.json"
    if cal.exists():
        log(f"  (measured budgets in {cal.relative_to(ROOT)})")
    if problems:
        log("PROBLEMS:")
        for p_ in problems:
            log(f"  - {p_}")
        raise SystemExit(1)
    log("dry run OK — safe to launch the real run")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rows", default="all",
                    help="comma list of row ids (R0a,R0b,...,R12) or 'all'")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--device", choices=["auto", "mps", "cpu"], default="auto")
    ap.add_argument("--out", default=str(ROOT / "results" / "transfer.json"))
    ap.add_argument("--force", action="store_true", help="re-run completed rows")
    ap.add_argument("--slice", type=int, default=0,
                    help="cap cells per corpus/target (smoke runs; 0 = full)")
    ap.add_argument("--g3-epochs", type=int, default=BALANCED["g3_epochs"])
    ap.add_argument("--strict-epochs", type=int, default=BALANCED["strict_epochs"])
    ap.add_argument("--default-epochs", type=int, default=BALANCED["default_epochs"])
    ap.add_argument("--ft-epochs", type=int, default=BALANCED["ft_epochs"])
    ap.add_argument("--dry-run", action="store_true",
                    help="check inputs + gene-space overlaps, no training")
    args = ap.parse_args()

    if args.rows.strip().lower() == "all":
        rows = [r.row for r in ROWS]
    else:
        rows = [r.strip() for r in args.rows.split(",") if r.strip()]
        unknown = [r for r in rows if r not in {x.row for x in ROWS}]
        if unknown:
            raise SystemExit(f"unknown row ids: {unknown} (known: {[x.row for x in ROWS]})")

    cfg = RunConfig(rows=rows, seeds=args.seeds,
                    device=resolve_device(args.device, allow_unresolved=args.dry_run),
                    out=Path(args.out),
                    force=args.force, slice=args.slice,
                    g3_epochs=args.g3_epochs, strict_epochs=args.strict_epochs,
                    default_epochs=args.default_epochs, ft_epochs=args.ft_epochs)

    log(f"config: rows={rows} seeds={cfg.seeds} device={cfg.device} "
        f"slice={cfg.slice or 'off'} balanced={cfg.balanced} out={cfg.out}")

    g1 = g1_genes()
    if args.dry_run:
        dry_run(cfg, g1)
        return

    state = load_state(cfg.out)
    state["config"] = {
        "seed": SEED, "device": cfg.device, "seeds": cfg.seeds,
        "balanced": cfg.balanced,
        "epochs": {"g3_refs": cfg.g3_epochs, "strict_refs": cfg.strict_epochs,
                   "default_refs": cfg.default_epochs, "fine_tune": cfg.ft_epochs},
        "slice": cfg.slice,
        "versions": {"python": platform.python_version()},
        "machine": platform.node(),
        "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    # record torch/scvi versions (imports torch — the real run only)
    import torch, scvi, anndata
    state["config"]["versions"].update(
        {"torch": torch.__version__, "scvi_tools": scvi.__version__,
         "anndata": anndata.__version__})
    save_state(state, cfg.out)

    row_objs = [r for r in ROWS if r.row in cfg.rows]
    f0_latents: dict = {}
    q_full_cache: dict = {}
    targets: dict = {}

    def get_target(name: str) -> dict:
        if name not in targets:
            t = load_target(name, n_rows=cfg.slice)
            targets[name] = t
            log(f"loaded target {name}: {t['obs_names'].shape[0]} cells, "
                f"{len(set(t['y']))} classes, {len(set(t['donors']))} donors")
        return targets[name]

    t_start = time.time()
    for row in row_objs:
        log(f"--- row {row.row} ({row.model} / ref={row.ref} / {row.variant} / {row.target}) ---")
        run_row(row, cfg, state, get_target(row.target), g1, f0_latents, q_full_cache)
    # release big targets at the end
    for t in targets.values():
        if "adata" in t:
            release(t["adata"])

    f1s = [r["mean"]["macro_f1"]["mean"] for r in state["rows"] if "mean" in r]
    log(f"=== DONE in {(time.time() - t_start)/3600:.2f} h — {len(state['rows'])} rows, "
        f"macro-F1 range {min(f1s):.3f}–{max(f1s):.3f} (headline anchors: 0.827 scVI / 0.924 totalVI) ===")
    log(f"results: {cfg.out}")


if __name__ == "__main__":
    main()
