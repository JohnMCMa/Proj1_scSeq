#!/usr/bin/env python3
"""CAR-T stretch driver: embedding-derived cell states vs clinical response.

GSE151511 (anti-CD19 CAR-T, DLBCL/tFL/PMBCL): 24 patients, 1:1 sample=donor,
RNA-only (32,740-gene hg19-era annotation, Ensembl IDs in ``var['gene_ids']``).
Response (3-mo PET-CT): CR 9 / PD 13 / PR 1 / NE 1 (committed:
``data/manifests/car_t_gse151511_samples.csv``).

Stretch question (docs/WRITUP.md): do embedding-derived cell states in the
infusion product relate to response? Design (assistant decision 2026-12-11,
see docs/WRITUP.md "CAR-T stretch" for the record):

  * Embedding: per-sample scVI (RNA only, project's primary RNA embedding,
    deterministic recipe via VIAdapter). Per-sample keeps the unit of analysis
    clean (one product per patient) and needs no cross-sample latent alignment;
    states are defined by marker annotation, which is sample-independent.
  * Gene space: default ``overlap`` = the CAR-T x Hao-full Ensembl intersection
    (19,116 genes; project harmonization policy: shared gene space). Options:
    ``g1`` (the 191-gene task space; 186 present in CAR-T — fast smoke runs),
    ``full`` (all 32,740 CAR-T genes).
  * States: per-sample KMeans (k configurable, default 8) on the scVI latent;
    each cluster is annotated by mean log1p expression of three marker panels
    (exhaustion / cytotoxic / naive-memory) and assigned the argmax panel;
    clusters whose top panel mean is below ``--state-floor`` are "other".
  * Association (patient level, n=24 — cells are pseudoreplicates): per-patient
    state composition vs response. Primary contrast CR (9) vs PD (13); PR/NE
    are singletons, reported descriptively only. Mann-Whitney U (exact where
    feasible) + rank-biserial effect size, Holm-corrected across the 4 state
    fractions. Histology is tabulated as a descriptive confounder.

Usage (embed stage trains models — run it user-launched, NOT from the AI
coding session, per AGENTS.md memory-separation policy):

  # 0. pre-flight: mapping join, gene-space audit, marker audit (no torch;
  #    safe in the 3.9 test venv)
  ./.venv/bin/python scripts/run_car_t_stretch.py --dry-run

  # 1. smoke test of the whole flow (CPU, tiny; a few minutes)
  ./.venv-ml/bin/python scripts/run_car_t_stretch.py --gene-space g1 \
      --slice 500 --device cpu --out results/car_t_stretch_smoke.json

  # 2. the real run (MPS; resumable — re-run the same command after an
  #    interruption; completed per-sample embeddings are skipped)
  ./.venv-ml/bin/python scripts/run_car_t_stretch.py --device mps

Outputs:
  results/car_t_stretch.json  — config, per-sample embed records, cluster->state
                                annotation, per-patient composition, association
                                (gitignored; incremental + crash-safe)
  results/car_t_stretch/latents/{sample}.npy, clusters/{sample}.npy
                                — per-sample artifacts (gitignored), so the
                                states/associate stages can re-run with a
                                different k without re-embedding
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

from scseqfm.config import SEED  # noqa: E402

# --------------------------------------------------------------------------- #
# Paths + design constants
# --------------------------------------------------------------------------- #
SAMPLES_CSV = ROOT / "data/manifests/car_t_gse151511_samples.csv"
CURATED = ROOT / "data/curated"
HAO_FULL = ROOT / "data/curated/hao2021_rna_cellxgene.h5ad"
GOLDEN = ROOT / "tests/golden/hao_subset_ci.h5ad"
RESULTS_DIR = ROOT / "results"

#: state marker panels (RNA symbols; all verified present in the CAR-T var via
#: the 2026-12-11 audit — docs/WRITUP.md). Exhaustion panels the project's
#: stretch TODO names ("cytotoxic vs exhausted"); naive/memory is the third
#: state axis (CD45RA/RO protein channels do not exist here — RNA isoforms
#: CCR7/SELL/TCF7 stand in).
STATE_PANELS: dict[str, tuple[str, ...]] = {
    "exhausted": ("PDCD1", "LAG3", "HAVCR2", "TOX", "CTLA4"),
    "cytotoxic": ("GZMB", "PRF1", "NKG7", "GNLY"),
    "naive_memory": ("CCR7", "SELL", "TCF7"),
}
#: context markers reported per cluster (descriptive; not used for state
#: assignment) — lineage identity of the product.
CONTEXT_MARKERS: tuple[str, ...] = ("CD3D", "CD3E", "CD8A", "CD4", "MS4A1", "CD14")

#: response classes present in the committed mapping
RESPONSE_ORDER = ("CR", "PD", "PR", "NE")


def sample_path(code: str) -> Path:
    return CURATED / f"car_t_gse151511__{code}.h5ad"


def log(msg: str):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


# --------------------------------------------------------------------------- #
# Mapping + gene space (pure — testable in the 3.9 venv)
# --------------------------------------------------------------------------- #
def load_sample_mapping(csv_path: Path = SAMPLES_CSV) -> list[dict]:
    """The committed sample->response mapping, sorted by sample code."""
    import pandas as pd

    df = pd.read_csv(csv_path)
    need = {"gsm", "sample_code", "response_3mo_pet_ct", "histology"}
    missing = need - set(df.columns)
    if missing:
        raise ValueError(f"{csv_path}: missing columns {sorted(missing)}")
    df = df.sort_values("sample_code").reset_index(drop=True)
    return df.to_dict(orient="records")


def car_t_ensembl(space: str, gene_space: str = "overlap") -> tuple[list[str], dict]:
    """Resolve the CAR-T gene space by Ensembl ID.

    ``space`` selects which CAR-T genes to keep:
      * ``overlap`` — the CAR-T x Hao-full Ensembl intersection (default;
        project harmonization policy: shared gene space)
      * ``g1``      — the 191-gene task space (antibody-target RNA genes of
        the golden fixture); only those present in CAR-T survive
      * ``full``    — all 32,740 CAR-T genes

    Returns (kept_ensembl_ids_sorted, audit_record). Raises on zero overlap.
    """
    # Validate the space name BEFORE any file I/O: an unknown space must fail
    # with ValueError, not with a FileNotFoundError from the first read_h5ad
    # below. (CI has no data/curated — the ungated rejects-unknown-space test
    # would otherwise error there; see docs/WRITUP.md failure cases.)
    if space not in ("overlap", "g1", "full"):
        raise ValueError(f"unknown space: {space!r}")

    import anndata as ad

    a = ad.read_h5ad(str(sample_path("ac01")))  # identical var across samples
    car_ens = sorted({str(g) for g in a.var["gene_ids"].astype(str)})
    record: dict = {"n_car_t": len(car_ens)}
    car_set = set(car_ens)

    if space == "full":
        kept = car_ens
    else:
        if space == "g1":
            g = ad.read_h5ad(str(GOLDEN))
            names = [str(v) for v in g.var_names]
            mod = g.var["modality"].astype(str).to_numpy()
            ref = {n for n, m in zip(names, mod) if m == "rna"}
        elif space == "overlap":
            h = ad.read_h5ad(str(HAO_FULL), backed="r")
            ref = {str(v) for v in h.var_names}
            h.file.close()
        else:
            raise ValueError(f"unknown space: {space!r}")
        kept = sorted(car_set & ref)
        record["n_reference"] = len(ref)
        record["n_intersection"] = len(kept)
        record["ratio_of_car_t"] = round(len(kept) / len(car_set), 6)
        record["missing_from_car_t"] = sorted(ref - car_set)
        if not kept:
            raise ValueError(
                f"gene-space alignment failed: 0 of {len(ref)} reference genes "
                f"found in the {len(car_set)}-gene CAR-T space"
            )
    record["n_kept"] = len(kept)
    record["space"] = space
    return kept, record


# --------------------------------------------------------------------------- #
# State annotation + association (pure — testable in the 3.9 venv)
# --------------------------------------------------------------------------- #
def annotate_clusters(panel_means: np.ndarray, floor: float = 0.1) -> list[str]:
    """Map each cluster to a state by its mean log1p marker-panel profile.

    ``panel_means`` is (n_clusters, n_panels) in STATE_PANELS order. Each
    cluster takes the argmax panel; clusters whose top panel mean is below
    ``floor`` are "other" (no state the panels can name). Ties broken by panel
    order (deterministic).
    """
    panel_means = np.asarray(panel_means, dtype=np.float64)
    if panel_means.ndim != 2 or panel_means.shape[1] != len(STATE_PANELS):
        raise ValueError(f"panel_means must be (n_clusters, {len(STATE_PANELS)})")
    states: list[str] = []
    for row in panel_means:
        top = int(np.argmax(row))
        states.append("other" if row[top] < floor else list(STATE_PANELS)[top])
    return states


def mannwhitney_report(x: np.ndarray, y: np.ndarray) -> dict:
    """Two-sided Mann-Whitney U + rank-biserial effect size (pure stats).

    Returns {"u", "p", "rank_biserial", "n_x", "n_y", "exact"}. Rank-biserial
    r = 2U/(n_x*n_y) - 1 with U the x-group statistic (scipy convention:
    U_x counts x>y pairs); r > 0 means x tends to be larger, r < 0 means y
    does. Exact p where scipy can compute it (small samples), else asymptotic
    (flagged).
    """
    from scipy import stats

    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n_x, n_y = x.size, y.size
    if n_x == 0 or n_y == 0:
        raise ValueError("both groups must be non-empty")
    exact = n_x * n_y <= 10_000_000  # scipy's exact MWU limit is generous
    try:
        res = stats.mannwhitneyu(x, y, alternative="two-sided",
                                 method="exact" if exact else "asymptotic")
        u, p = float(res.statistic), float(res.pvalue)
        exact_used = exact
    except ValueError:
        res = stats.mannwhitneyu(x, y, alternative="two-sided")
        u, p = float(res.statistic), float(res.pvalue)
        exact_used = False
    r_rb = 2.0 * u / (n_x * n_y) - 1.0
    return {"u": u, "p": p, "rank_biserial": r_rb,
            "n_x": n_x, "n_y": n_y, "exact": exact_used}


def holm_correct(pvals: list[float]) -> list[float]:
    """Holm-Bonferroni adjustment (step-down; deterministic)."""
    n = len(pvals)
    order = np.argsort(pvals)
    adjusted = [0.0] * n
    running = 0.0
    for rank, idx in enumerate(order):
        val = (n - rank) * pvals[idx]
        running = max(running, val)
        adjusted[idx] = min(1.0, running)
    return adjusted


# --------------------------------------------------------------------------- #
# Driver state
# --------------------------------------------------------------------------- #
@dataclass
class RunConfig:
    samples: list[str]
    gene_space: str
    device: str
    out: Path
    slice: int
    k: int
    state_floor: float
    force: bool
    n_latent: int = 10


def load_state(out: Path) -> dict:
    if out.exists():
        return json.loads(out.read_text())
    return {"config": None, "embeddings": {}, "clusters": {}, "patients": {},
            "association": None}


def save_state(state: dict, out: Path):
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(json.dumps(state, indent=2))
    os.replace(tmp, out)  # crash-safe


# --------------------------------------------------------------------------- #
# Stage 1: per-sample scVI embedding
# --------------------------------------------------------------------------- #
def embed_samples(cfg: RunConfig, state: dict, kept_ens: list[str],
                  mapping: list[dict]):
    """Train one scVI per sample; persist latents + the gene-space audit.

    Resumable: a sample whose latent .npy already exists (and is not forced)
    is skipped. Latents are float32 (n_cells x n_latent) in row order of the
    curated h5ad.
    """
    from scseqfm.models.vi import VIAdapter, align_gene_space

    lat_dir = cfg.out.parent / "car_t_stretch" / "latents"
    lat_dir.mkdir(parents=True, exist_ok=True)

    state["config"] = {
        "gene_space": cfg.gene_space, "device": cfg.device,
        "slice": cfg.slice, "k": cfg.k, "state_floor": cfg.state_floor,
        "n_latent": cfg.n_latent,
        "seed": SEED, "python": platform.python_version(),
        "date": time.strftime("%Y-%m-%d"),
    }
    state["gene_space_audit"] = {"n_kept": len(kept_ens), "space": cfg.gene_space}

    for rec in mapping:
        code = rec["sample_code"]
        if code not in cfg.samples:
            continue
        lat_path = lat_dir / f"{code}.npy"
        if lat_path.exists() and not cfg.force:
            log(f"{code}: latent exists — skip (use --force to re-run)")
            continue

        import anndata as ad

        a = ad.read_h5ad(str(sample_path(code)))
        if cfg.slice and a.n_obs > cfg.slice:
            a = a[:cfg.slice].copy()
        # restrict to the resolved Ensembl space (var is symbol-keyed; the
        # Ensembl ID lives in var['gene_ids'])
        ens = np.asarray(a.var["gene_ids"].astype(str))
        keep_mask = np.isin(ens, kept_ens)
        a = a[:, keep_mask].copy()
        a.var_names = ens[keep_mask]  # Ensembl-keyed for the model
        rec_align = align_gene_space(a.var_names, kept_ens)

        log(f"{code}: {a.n_obs} cells x {a.n_vars} genes — scVI "
            f"(n_latent={cfg.n_latent}, {cfg.device})")
        t0 = time.time()
        adapter = VIAdapter(modality="rna", n_latent=cfg.n_latent,
                            seed=SEED, device=cfg.device)
        # a.X is CSC sparse with raw counts — VIAdapter.fit densifies/converts
        adapter.fit(X=a.X, var_names=[str(v) for v in a.var_names],
                    obs_names=[str(o) for o in a.obs_names])
        latent = adapter.embed()
        runtime = time.time() - t0

        np.save(lat_path, np.asarray(latent, dtype=np.float32))
        state["embeddings"][code] = {
            "n_cells": int(a.n_obs), "n_genes": int(a.n_vars),
            "runtime_s": round(runtime, 1),
            "gene_alignment": rec_align,
            "latent": os.path.relpath(lat_path, ROOT),
            "response": rec["response_3mo_pet_ct"],
            "histology": rec["histology"], "gsm": rec["gsm"],
        }
        save_state(state, cfg.out)
        del a, adapter, latent
        gc.collect()
        try:
            import torch
            if torch.backends.mps.is_available():
                torch.backends.mps.empty_cache()
        except Exception:
            pass
        log(f"{code}: done in {runtime:.0f}s -> {lat_path.name}")


# --------------------------------------------------------------------------- #
# Stage 2+3: cluster -> states -> patient composition -> association
# --------------------------------------------------------------------------- #
def cluster_and_associate(cfg: RunConfig, state: dict, mapping: list[dict]):
    """Per-sample KMeans on the latent; annotate clusters; patient-level
    composition vs response. Pure numpy/sklearn/scipy — runs in .venv."""
    from sklearn.cluster import KMeans

    lat_dir = cfg.out.parent / "car_t_stretch" / "latents"
    clu_dir = cfg.out.parent / "car_t_stretch" / "clusters"
    clu_dir.mkdir(parents=True, exist_ok=True)
    panel_names = list(STATE_PANELS)            # state names (output keys)
    panel_tuples = list(STATE_PANELS.values())  # marker tuples (computation)

    # marker mean-expression lookup per sample (for cluster annotation):
    # computed from the curated h5ads (log1p of raw counts, mean per cluster)
    for rec in mapping:
        code = rec["sample_code"]
        if code not in cfg.samples:
            continue
        lat_path = lat_dir / f"{code}.npy"
        if not lat_path.exists():
            raise SystemExit(f"{code}: latent missing — run the embed stage first")
        latent = np.load(lat_path)
        k = min(cfg.k, latent.shape[0])
        km = KMeans(n_clusters=k, random_state=SEED, n_init=10)
        labels = km.fit_predict(latent)
        np.save(clu_dir / f"{code}.npy", labels)

        # panel scores per cluster: for each cluster, the mean log1p expression
        # of each panel's markers (mean over the panel's genes x the cluster's
        # cells). Marker columns are read by symbol — the curated file's var
        # index is symbol-keyed. Only the ~12 panel columns are densified.
        import anndata as ad

        a = ad.read_h5ad(str(sample_path(code)))
        if cfg.slice and a.n_obs > cfg.slice:
            a = a[:cfg.slice].copy()
        names = np.asarray(a.var_names.astype(str))
        X = a.X
        panel_scores = np.zeros((k, len(panel_tuples)))
        context_scores = np.zeros((k, len(CONTEXT_MARKERS)))
        for pi, panel in enumerate(panel_tuples):
            cols = [int(np.where(names == m)[0][0]) for m in panel if m in names]
            if not cols:
                continue
            sub = X[:, cols]
            sub = np.asarray(sub.todense()) if hasattr(sub, "todense") else np.asarray(sub)
            sub = np.log1p(np.asarray(sub, dtype=np.float64))
            for ci in range(k):
                rows = labels == ci
                panel_scores[ci, pi] = sub[rows].mean() if rows.any() else 0.0
        for ci, m in enumerate(CONTEXT_MARKERS):
            idx = int(np.where(names == m)[0][0]) if m in names else -1
            if idx < 0:
                continue
            col = X[:, idx]
            col = np.asarray(col.todense()).ravel() if hasattr(col, "todense") else np.asarray(col).ravel()
            col = np.log1p(np.asarray(col, dtype=np.float64))
            for cj in range(k):
                rows = labels == cj
                context_scores[cj, ci] = col[rows].mean() if rows.any() else 0.0
        del a, X
        states = annotate_clusters(panel_scores, floor=cfg.state_floor)

        state["clusters"][code] = {
            "k": int(k), "inertia": float(km.inertia_),
            "panel_means": {p: [round(float(v), 4) for v in panel_scores[:, i]]
                            for i, p in enumerate(panel_names)},
            "context_means": {m: [round(float(v), 4) for v in context_scores[:, i]]
                              for i, m in enumerate(CONTEXT_MARKERS)},
            "cluster_states": {str(i): s for i, s in enumerate(states)},
            "cluster_sizes": {str(i): int((labels == i).sum()) for i in range(k)},
            "labels": os.path.relpath(clu_dir / f"{code}.npy", ROOT),
        }
        save_state(state, cfg.out)

        # patient-level state composition
        comp = {p: 0.0 for p in panel_names + ["other"]}
        for i, s in enumerate(states):
            comp[s] += int((labels == i).sum())
        n = latent.shape[0]
        state["patients"][code] = {
            "response": rec["response_3mo_pet_ct"],
            "histology": rec["histology"],
            "n_cells": int(n),
            "state_fractions": {p: round(comp[p] / n, 6)
                                for p in panel_names + ["other"]},
        }
        save_state(state, cfg.out)
        del latent, km
        gc.collect()

    # association: CR vs PD per state fraction (patient level; cells are
    # pseudoreplicates within a patient)
    codes = [c for c in cfg.samples if c in state["patients"]]
    cr = [c for c in codes if state["patients"][c]["response"] == "CR"]
    pd_ = [c for c in codes if state["patients"][c]["response"] == "PD"]
    assoc: dict = {"contrast": "CR vs PD", "n_cr": len(cr), "n_pd": len(pd_),
                   "other_response": {
                       r: sum(1 for c in codes
                              if state["patients"][c]["response"] == r)
                       for r in ("PR", "NE")},
                   "tests": {}}
    if cr and pd_:
        feats = panel_names + ["other"]
        pvals, keys = [], []
        for f in feats:
            x = np.array([state["patients"][c]["state_fractions"][f]
                          for c in cr])
            y = np.array([state["patients"][c]["state_fractions"][f]
                          for c in pd_])
            if np.all(x == y):
                continue  # constant feature — no test
            rep = mannwhitney_report(x, y)
            assoc["tests"][f] = rep
            pvals.append(rep["p"])
            keys.append(f)
        if pvals:
            adj = holm_correct(pvals)
            for f, q in zip(keys, adj):
                assoc["tests"][f]["p_holm"] = q
        # descriptive: histology x response table
        hist = {}
        for c in codes:
            r = state["patients"][c]["response"]
            h = state["patients"][c]["histology"]
            hist.setdefault(h, {}).setdefault(r, 0)
            hist[h][r] += 1
        assoc["histology_by_response"] = hist
    state["association"] = assoc
    save_state(state, cfg.out)


# --------------------------------------------------------------------------- #
# Dry run (no torch)
# --------------------------------------------------------------------------- #
def dry_run(cfg: RunConfig):
    import anndata as ad

    mapping = load_sample_mapping()
    counts = {r: sum(1 for m in mapping if m["response_3mo_pet_ct"] == r)
              for r in RESPONSE_ORDER}
    log(f"sample mapping: {len(mapping)} samples — "
        + ", ".join(f"{r}={counts[r]}" for r in RESPONSE_ORDER))
    for rec in mapping:
        p = sample_path(rec["sample_code"])
        if not p.exists():
            raise SystemExit(f"missing curated file: {p}")
    log("all 24 curated h5ads present")

    kept, audit = car_t_ensembl(cfg.gene_space)
    log(f"gene space '{cfg.gene_space}': keeping {audit['n_kept']} genes"
        + (f" (missing from CAR-T: {audit['missing_from_car_t']})"
           if "missing_from_car_t" in audit and audit["missing_from_car_t"] else ""))

    # marker audit across all samples (detection rate = fraction of cells
    # with >=1 count) — the stretch-relevant markers
    panels = [m for panel in STATE_PANELS.values() for m in panel]
    ctx = list(CONTEXT_MARKERS)
    check = panels + [m for m in ctx if m not in panels]
    det = {m: [] for m in check}
    for rec in mapping:
        a = ad.read_h5ad(str(sample_path(rec["sample_code"])))
        for m in check:
            if m in a.var_names:
                col = a[:, m].X
                col = np.asarray(col.todense()).ravel() if hasattr(col, "todense") else np.asarray(col).ravel()
                det[m].append(float((col > 0).mean()))
            else:
                det[m].append(0.0)
        del a
        gc.collect()
    log("marker detection (mean across 24 samples):")
    for m in check:
        vals = det[m]
        log(f"  {m:8s} {np.mean(vals):.4f}" + ("" if np.mean(vals) > 0 else "  <- ABSENT"))

    # pure-logic self-checks
    pm = np.array([[0.5, 0.1, 0.05], [0.05, 0.4, 0.1], [0.01, 0.02, 0.01]])
    assert annotate_clusters(pm, floor=0.1) == ["exhausted", "cytotoxic", "other"]
    # Holm on [0.01, 0.04, 0.03]: step-down (n-rank)*p -> [0.03, 0.06, 0.06]
    assert holm_correct([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06]
    rng = np.random.default_rng(SEED)
    rep = mannwhitney_report(rng.normal(size=30), rng.normal(size=30, loc=0.5))
    log(f"mannwhitney_report self-check: p={rep['p']:.3g} r_rb={rep['rank_biserial']:.3f}")
    log("dry run OK — no models trained")


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--samples", default="all",
                    help="comma-separated sample codes (ac01..ac24) or 'all'")
    ap.add_argument("--gene-space", default="overlap",
                    choices=["overlap", "g1", "full"])
    ap.add_argument("--device", default="auto", help="auto|mps|cpu")
    ap.add_argument("--out", default=str(RESULTS_DIR / "car_t_stretch.json"))
    ap.add_argument("--slice", type=int, default=0,
                    help="cap cells per sample (smoke runs)")
    ap.add_argument("--k", type=int, default=8, help="KMeans clusters per sample")
    ap.add_argument("--state-floor", type=float, default=0.1)
    ap.add_argument("--n-latent", type=int, default=10)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    mapping = load_sample_mapping()
    samples = ([m["sample_code"] for m in mapping] if args.samples == "all"
               else [s.strip() for s in args.samples.split(",")])
    unknown = set(samples) - {m["sample_code"] for m in mapping}
    if unknown:
        raise SystemExit(f"unknown sample codes: {sorted(unknown)}")

    device = args.device
    if device == "auto":
        try:
            import torch
            device = "mps" if torch.backends.mps.is_available() else "cpu"
        except ImportError:
            device = "cpu"

    cfg = RunConfig(samples=samples, gene_space=args.gene_space,
                    device=device, out=Path(args.out), slice=args.slice,
                    k=args.k, state_floor=args.state_floor,
                    force=args.force, n_latent=args.n_latent)

    if args.dry_run:
        dry_run(cfg)
        return

    state = load_state(cfg.out)
    kept_ens, audit = car_t_ensembl(cfg.gene_space)
    log(f"gene space '{cfg.gene_space}': {len(kept_ens)} genes")

    # stage 1: embeddings (skips completed samples)
    embed_samples(cfg, state, kept_ens, mapping)
    # stages 2+3: cluster -> states -> association
    cluster_and_associate(cfg, state, mapping)

    log(f"wrote {cfg.out}")
    assoc = state.get("association") or {}
    if assoc.get("tests"):
        log("association (CR vs PD):")
        for f, rep in assoc["tests"].items():
            log(f"  {f:14s} p={rep['p']:.4g} p_holm={rep.get('p_holm', float('nan')):.4g} "
                f"r_rb={rep['rank_biserial']:+.3f}")


if __name__ == "__main__":
    main()