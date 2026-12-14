#!/usr/bin/env python3
"""Geneformer fine-tune ladder driver (G0-G3) — docs/GF_FINETUNE_SPEC.md.

The ladder on the golden CI fixture (tests/golden/hao_subset_ci.h5ad, RNA
part = the 191-gene task space), donor-held-out evaluation (donor_split,
test_fraction=0.2), scored by the shared harness (macro-F1, rare-type recall,
ECE, Brier; abstention-as-error convention):

    G0  zero-shot frozen backbone + sklearn LogReg   (control; expect ~0.818)
    G1  frozen backbone (eval mode) + trained linear head
    G2  last-4-layer partial fine-tune + head
    G3  full fine-tune + head

One recipe for all fine-tune rows (no search — spec §5): AdamW, weight_decay
0.01, epochs=10 (--epochs), batch_size 32, per-epoch seeded shuffle; lr =
adapter default (1e-3 head, 3e-5 partial/full).

State/resume conventions mirror scripts/run_transfer.py (helpers imported
from it: crash-safe atomic JSON, per-seed records, mean±std aggregation).

Usage:
    ./.venv-ml/bin/python scripts/run_gf_finetune.py --dry-run
    ./.venv-ml/bin/python scripts/run_gf_finetune.py --rows all --seeds 5 --device mps
    ./.venv-ml/bin/python scripts/run_gf_finetune.py --rows G1,G2 --seeds 1 --slice 300  # smoke
"""

from __future__ import annotations

import argparse
import importlib.util
import json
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
from scseqfm.models.geneformer import DEFAULT_CHECKPOINT, GeneformerAdapter  # noqa: E402
from scseqfm.splits import donor_split  # noqa: E402
from run_evaluation import LogRegClassifier, evaluate_classifier, load_h5ad_parts  # noqa: E402
from run_transfer import (  # noqa: E402
    log, resolve_device, load_state, save_state, row_record, seed_done, _ms,
)

H5AD_GOLDEN = ROOT / "tests" / "golden" / "hao_subset_ci.h5ad"


@dataclass(frozen=True)
class Row:
    row: str
    variant: Optional[str]   # None = G0 zero-shot frozen probe
    n_layers: Optional[int]  # partial-variant depth (unused otherwise)
    note: str = ""


ROWS = [
    Row("G0", None, None, "zero-shot frozen backbone + LogReg (control)"),
    Row("G1", "head", None, "frozen backbone (eval mode) + linear head"),
    Row("G2", "partial", 4, "last-4-layer partial fine-tune + head"),
    Row("G3", "full", None, "full fine-tune + head"),
]


# --------------------------------------------------------------------------- #
# Config / data
# --------------------------------------------------------------------------- #
@dataclass
class RunConfig:
    rows: list
    seeds: int
    device: str
    out: Path
    force: bool
    slice: int = 0                 # 0 = full; else cap cells for smoke runs
    epochs: int = 10               # fine-tune epochs for G1-G3 (spec §5 recipe)


def load_data(n_rows: int = 0) -> dict:
    """Golden CI fixture -> RNA matrix + labels + donors. n_rows>0 slices the
    first n_rows cells (smoke runs)."""
    parts = load_h5ad_parts(H5AD_GOLDEN)
    y = parts["obs"]["celltype.l1"].astype(str).to_numpy()
    donors = parts["obs"]["donor_id"].astype(str).to_numpy()
    rna = parts["rna"]
    rna_names = parts["rna_names"]
    if n_rows and rna.shape[0] > n_rows:
        rna, y, donors = rna[:n_rows], y[:n_rows], donors[:n_rows]
    return {"rna": rna, "rna_names": rna_names, "y": y, "donors": donors}


# --------------------------------------------------------------------------- #
# Row execution
# --------------------------------------------------------------------------- #
def run_row(row: Row, cfg: RunConfig, state: dict, data: dict):
    rec = row_record(state, row.row)
    if rec is None:
        rec = {"row": row.row, "variant": row.variant, "note": row.note,
               "device": cfg.device, "seeds": []}
        state["rows"].append(rec)
    if not cfg.force and all(seed_done(rec, SEED + s) for s in range(cfg.seeds)):
        log(f"{row.row}: complete ({len(rec['seeds'])} seeds) — skipping")
        return

    y, donors = data["y"], data["donors"]
    rna, rna_names = data["rna"], data["rna_names"]
    for s in range(cfg.seeds):
        seed = SEED + s
        if not cfg.force and seed_done(rec, seed):
            continue
        split = donor_split(donors, test_fraction=0.2, seed=seed)
        train_idx = np.where(split.train)[0]
        test_idx = np.where(split.test)[0]
        t0 = time.time()

        # fresh adapter per (row, seed): G2/G3 mutate the backbone, so every
        # row must start from the pristine frozen checkpoint (no carry-over).
        ad = GeneformerAdapter(device=cfg.device)
        if row.variant is None:  # G0: zero-shot frozen probe + LogReg
            ad.fit(rna, var_names=rna_names)
            emb = ad.embed()
            clf = LogRegClassifier(seed=seed)
            clf.fit(emb[train_idx], y[train_idx])
            y_prob = clf.predict_proba(emb[test_idx])
            classes = clf.classes
        else:
            ad.finetune(rna[train_idx], y[train_idx], var_names=rna_names,
                        variant=row.variant,
                        n_layers=row.n_layers if row.n_layers is not None else 4,
                        epochs=cfg.epochs)
            y_prob = ad.predict_proba(rna[test_idx], var_names=rna_names)
            classes = ad.finetune_classes

        m = evaluate_classifier(y[test_idx], y_prob, classes=classes)
        rec["seeds"].append({
            "seed": seed,
            "n_train": int(len(train_idx)), "n_test": int(len(test_idx)),
            "train_donors": int(len(set(donors[train_idx]))),
            "test_donors": int(len(set(donors[test_idx]))),
            **m,
            "wall_time_s": round(time.time() - t0, 1),
        })
        save_state(state, cfg.out)
        log(f"{row.row} seed {seed}: macro-F1 {m['macro_f1']:.4f} "
            f"rare {m['rare_type_recall']:.4f} "
            f"({len(test_idx)} test cells, {len(set(donors[test_idx]))} donors, "
            f"{rec['seeds'][-1]['wall_time_s']}s)")

    vals = {k: [sd[k] for sd in rec["seeds"] if k in sd] for k in
            ("macro_f1", "rare_type_recall", "ece", "brier")}
    rec["mean"] = {k: _ms(v) for k, v in vals.items()}
    save_state(state, cfg.out)
    log(f"{row.row} done: macro-F1 "
        f"{rec['mean']['macro_f1']['mean']:.4f}"
        + (f" ± {rec['mean']['macro_f1'].get('std', 0):.4f}"
           if len(rec["seeds"]) > 1 else ""))


# --------------------------------------------------------------------------- #
# Dry run (no torch needed: backed reads + token-dictionary math only)
# --------------------------------------------------------------------------- #
def dry_run(cfg: RunConfig):
    import anndata as ad

    log("=== DRY RUN (no training) ===")
    problems = []
    ok = H5AD_GOLDEN.exists()
    log(f"  input golden    {str(H5AD_GOLDEN.relative_to(ROOT)):48s} "
        f"{'OK' if ok else 'MISSING'}")
    if not ok:
        problems.append(f"missing input: {H5AD_GOLDEN}")
    else:
        a = ad.read_h5ad(str(H5AD_GOLDEN), backed="r")
        n, m = a.n_obs, a.n_vars
        mod = a.var["modality"].astype(str) if "modality" in a.var else None
        n_rna = int((mod == "rna").sum()) if mod is not None else m
        a.file.close()
        log(f"            {n} cells x {m} vars ({n_rna} RNA)")

    ckpt_ok = DEFAULT_CHECKPOINT.exists()
    log(f"  checkpoint      {str(DEFAULT_CHECKPOINT):48s} "
        f"{'OK' if ckpt_ok else 'MISSING'}")
    if not ckpt_ok:
        problems.append(f"Geneformer V2-104M weights not downloaded: "
                        f"{DEFAULT_CHECKPOINT}")

    # token-dictionary coverage of the task space (pure numpy path)
    rna_names = None
    if ok:
        data = load_data(cfg.slice)
        rna_names = data["rna_names"]
        y, donors = data["y"], data["donors"]
        log(f"            {len(set(y))} label classes, {len(set(donors))} donors"
            + (f", sliced to {cfg.slice} cells" if cfg.slice else ""))
        ad_probe = GeneformerAdapter()
        kept, dropped = ad_probe.vocab_coverage(rna_names)
        log(f"  gene vocab:     {len(kept)}/{len(rna_names)} task-space genes "
            f"in the V2 token dictionary ({len(dropped)} OOV)")
        if len(kept) == 0:
            problems.append("no task-space genes in the V2 token dictionary")

    has_torch = importlib.util.find_spec("torch") is not None
    has_tf = importlib.util.find_spec("transformers") is not None
    log(f"  torch:          {'OK' if has_torch else 'MISSING'} | "
        f"transformers: {'OK' if has_tf else 'MISSING'}")
    if cfg.device not in ("auto", "cpu", "mps"):
        problems.append(f"unknown device: {cfg.device}")

    for row in ROWS:
        if row.row not in cfg.rows:
            continue
        ep = "—" if row.variant is None else cfg.epochs
        log(f"  row {row.row:3s} variant={str(row.variant):8s} epochs={ep} "
            f"| {row.note}")
    log(f"  rows: {len(cfg.rows)} | seeds: {cfg.seeds} | device: {cfg.device}"
        + (" | SLICED (smoke)" if cfg.slice else ""))
    if problems:
        log("PROBLEMS:")
        for p in problems:
            log(f"  - {p}")
        raise SystemExit(1)
    log("dry run OK — safe to launch the real run")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rows", default="all",
                    help="comma list of row ids (G0,G1,G2,G3) or 'all'")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--device", choices=["auto", "mps", "cpu"], default="auto")
    ap.add_argument("--out", default=str(ROOT / "results" / "gf_finetune.json"))
    ap.add_argument("--force", action="store_true", help="re-run completed rows")
    ap.add_argument("--slice", type=int, default=0,
                    help="cap cells (smoke runs; 0 = full)")
    ap.add_argument("--epochs", type=int, default=10,
                    help="fine-tune epochs for G1-G3 (spec §5 recipe)")
    ap.add_argument("--dry-run", action="store_true",
                    help="check inputs + vocab coverage, no training")
    args = ap.parse_args()

    if args.rows.strip().lower() == "all":
        rows = [r.row for r in ROWS]
    else:
        rows = [r.strip() for r in args.rows.split(",") if r.strip()]
        unknown = [r for r in rows if r not in {x.row for x in ROWS}]
        if unknown:
            raise SystemExit(f"unknown row ids: {unknown} (known: {[x.row for x in ROWS]})")
    if args.epochs < 1:
        raise SystemExit("--epochs must be >= 1")

    cfg = RunConfig(rows=rows, seeds=args.seeds,
                    device=resolve_device(args.device, allow_unresolved=args.dry_run),
                    out=Path(args.out), force=args.force,
                    slice=args.slice, epochs=args.epochs)

    log(f"config: rows={rows} seeds={cfg.seeds} device={cfg.device} "
        f"slice={cfg.slice or 'off'} epochs={cfg.epochs} out={cfg.out}")

    if args.dry_run:
        dry_run(cfg)
        return

    state = load_state(cfg.out)
    state["config"] = {
        "seed": SEED, "device": cfg.device, "seeds": cfg.seeds,
        "epochs": cfg.epochs, "slice": cfg.slice,
        "input": str(H5AD_GOLDEN.relative_to(ROOT)),
        "versions": {"python": platform.python_version()},
        "machine": platform.node(),
        "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    import torch, transformers, anndata  # real run only
    state["config"]["versions"].update(
        {"torch": torch.__version__, "transformers": transformers.__version__,
         "anndata": anndata.__version__})
    save_state(state, cfg.out)

    data = load_data(cfg.slice)
    log(f"loaded {H5AD_GOLDEN.name}: {data['rna'].shape[0]} cells, "
        f"{len(set(data['y']))} label classes, {len(set(data['donors']))} donors, "
        f"{len(data['rna_names'])} RNA genes")

    row_objs = [r for r in ROWS if r.row in cfg.rows]
    for row in row_objs:
        run_row(row, cfg, state, data)

    log(f"wrote {len(state['rows'])} rows to {cfg.out}")


if __name__ == "__main__":
    main()
