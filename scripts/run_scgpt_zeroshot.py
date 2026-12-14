#!/usr/bin/env python
"""scGPT zero-shot row driver — the scGPT counterpart of run_gf_finetune.py.

Produces the **S0** row of the foundation-model comparison: frozen scGPT
whole-human cell embeddings (``ScGPTAdapter.embed``, the official
``get_batch_cell_embeddings`` path reproduced in-process for macOS) +
sklearn logistic regression, evaluated with the project's standard harness
(``donor_split(test_fraction=0.2)``, 5 seeds, macro-F1 / rare-type recall /
ECE / Brier) on the golden CI fixture — directly comparable to the scVI/totalVI
headline rows (WRITUP "First real results") and the Geneformer G0-G3 ladder.

There is **no fine-tune ladder here**: scGPT zero-shot is a single frozen
backbone row (the fine-tune ladder is a Geneformer-only experiment, see
docs/GF_FINETUNE_SPEC.md). Resumable + crash-safe JSON state, same protocol as
run_transfer.py / run_gf_finetune.py.

Run (from the repo root):
    # environment check only (no weights needed for the JSON-path checks):
    ./.venv-scgpt/bin/python scripts/run_scgpt_zeroshot.py --dry-run

    # the real row (5 seeds; CPU — see the MPS note):
    ./.venv-scgpt/bin/python scripts/run_scgpt_zeroshot.py --seeds 5 --device cpu

MPS note: scGPT 0.2.4 + torch 2.3.1 on MPS raises
``NotImplementedError: aten::_nested_tensor_from_mask_left_aligned`` — the
operator is not implemented for MPS, and torch's ``TransformerEncoder`` calls
it whenever ``src_key_padding_mask`` is not None (the official
``get_batch_cell_embeddings`` always passes one, even with zero padding).
Workarounds: ``PYTORCH_ENABLE_MPS_FALLBACK=1`` (per-op CPU fallback) or CPU.
The S0 row uses CPU (deterministic; matches the Geneformer zero-shot row).
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from scseqfm.config import SEED  # noqa: E402
from scseqfm.models.scgpt import DEFAULT_CHECKPOINT, ScGPTAdapter  # noqa: E402
from scseqfm.splits import donor_split  # noqa: E402
from run_evaluation import (  # noqa: E402
    LogRegClassifier,
    evaluate_classifier,
    load_h5ad_parts,
)
from run_transfer import (  # noqa: E402
    log,
    resolve_device,
    load_state,
    save_state,
    row_record,
    seed_done,
    _ms,
)

H5AD_GOLDEN = ROOT / "tests" / "golden" / "hao_subset_ci.h5ad"
SYMBOL_MAP = ROOT / "tests" / "golden" / "scgpt_task_space_symbols.json"


@dataclass
class RunConfig:
    seeds: int
    device: str
    out: Path
    force: bool
    slice: int


def load_symbol_map() -> dict:
    """ENSG -> symbol mapping for the task space (committed fixture)."""
    if not SYMBOL_MAP.exists():
        raise SystemExit(
            f"missing symbol-map fixture: {SYMBOL_MAP} "
            "(regenerate: ./.venv/bin/python scripts/"
            "make_scgpt_symbol_map.py)")
    with open(SYMBOL_MAP) as fh:
        return json.load(fh)


def load_data(n_rows: int = 0):
    """Golden fixture -> (rna, symbols, y, donors, unmapped).

    The scGPT vocabulary is symbol-keyed, so the fixture's Ensembl-keyed RNA
    matrix is mapped ENSG -> symbol first (the committed fixture covers all
    191 task-space genes; unmapped genes would pass through as Ensembl ids
    and be dropped column-wise by the adapter — counted, never silent).
    """
    parts = load_h5ad_parts(H5AD_GOLDEN)
    y = parts["obs"]["celltype.l1"].astype(str).to_numpy()
    donors = parts["obs"]["donor_id"].astype(str).to_numpy()
    rna = parts["rna"]
    rna_names = parts["rna_names"]
    if n_rows and rna.shape[0] > n_rows:
        rna, y, donors = rna[:n_rows], y[:n_rows], donors[:n_rows]
    smap = load_symbol_map()
    symbols = [smap.get(str(g), str(g)) for g in rna_names]
    unmapped = sum(1 for g in rna_names if str(g) not in smap)
    return {"rna": rna, "symbols": symbols, "y": y, "donors": donors,
            "unmapped": unmapped, "rna_names": rna_names}


def run_row(cfg: RunConfig, state: dict, data: dict) -> None:
    """S0: frozen scGPT whole-human embeddings + LogReg, per-seed donor split."""
    rec = row_record(state, "S0")
    if rec is None:
        rec = {"row": "S0", "note": "zero-shot frozen scGPT embeddings + LogReg",
               "device": cfg.device, "seeds": []}
        state["rows"].append(rec)
    if not cfg.force and all(seed_done(rec, SEED + s) for s in range(cfg.seeds)):
        log("S0: complete — skipping")
        return

    rna, symbols = data["rna"], data["symbols"]
    y, donors = data["y"], data["donors"]
    for s in range(cfg.seeds):
        seed = SEED + s
        if not cfg.force and seed_done(rec, seed):
            continue
        split = donor_split(donors, test_fraction=0.2, seed=seed)
        tr = np.where(split.train)[0]
        te = np.where(split.test)[0]
        t0 = time.time()
        ad = ScGPTAdapter(device=cfg.device)
        ad.fit(rna, var_names=symbols)
        emb = ad.embed()
        clf = LogRegClassifier(seed=seed)
        clf.fit(emb[tr], y[tr])
        m = evaluate_classifier(y[te], clf.predict_proba(emb[te]),
                                classes=clf.classes)
        rec["seeds"].append({
            "seed": seed,
            "n_train": int(len(tr)), "n_test": int(len(te)),
            "train_donors": int(len(set(donors[tr]))),
            "test_donors": int(len(set(donors[te]))),
            **m,
            "wall_time_s": round(time.time() - t0, 1),
        })
        save_state(state, cfg.out)
        log(f"S0 seed {seed}: macro-F1 {m['macro_f1']:.4f} "
            f"rare {m['rare_type_recall']:.4f} "
            f"({len(te)} test cells, {len(set(donors[te]))} donors, "
            f"{rec['seeds'][-1]['wall_time_s']}s)")

    vals = {k: [sd[k] for sd in rec["seeds"] if k in sd] for k in
            ("macro_f1", "rare_type_recall", "ece", "brier")}
    rec["mean"] = {k: _ms(v) for k, v in vals.items()}
    save_state(state, cfg.out)
    log(f"S0 done: macro-F1 "
        f"{rec['mean']['macro_f1']['mean']:.4f}"
        + (f" ± {rec['mean']['macro_f1'].get('std', 0):.4f}"
           if len(rec["seeds"]) > 1 else ""))


def dry_run(cfg: RunConfig) -> None:
    """Check inputs + vocabulary coverage without loading weights."""
    ok = True
    if not H5AD_GOLDEN.exists():
        log(f"MISSING golden fixture: {H5AD_GOLDEN}")
        ok = False
    else:
        log(f"golden fixture: {H5AD_GOLDEN.name} "
            f"({H5AD_GOLDEN.stat().st_size / 1e6:.1f} MB)")
    try:
        smap = load_symbol_map()
        log(f"symbol map: {len(smap)} ENSG->symbol entries")
    except SystemExit as exc:
        log(f"MISSING symbol map: {exc}")
        ok = False
        smap = {}
    try:
        import torch  # noqa: F401
        import scgpt  # noqa: F401
        log(f"stack: torch {importlib.metadata.version('torch')}, "
            f"scgpt {importlib.metadata.version('scgpt')}, "
            f"torchtext {importlib.metadata.version('torchtext')}")
    except ImportError as exc:
        log(f"MISSING stack: {exc}")
        ok = False
    if DEFAULT_CHECKPOINT.exists():
        try:
            ad = ScGPTAdapter()
            genes = sorted(set(smap.values()))  # symbols — vocab is symbol-keyed
            kept, dropped = ad.vocab_coverage(genes)
            log(f"vocabulary coverage: {len(kept)}/{len(genes)} task-space "
                f"genes in vocab (dropped: {len(dropped)})")
            if not kept:
                log("FATAL: no task-space genes in vocabulary — the symbol "
                    "map and vocab.json are mismatched")
                ok = False
            elif dropped:
                log(f"  dropped (first 10): {dropped[:10]}")
        except FileNotFoundError as exc:
            log(f"checkpoint incomplete: {exc}")
            ok = False
    else:
        log(f"MISSING checkpoint: {DEFAULT_CHECKPOINT} "
            "(download per data/manifests/reference.lock.yaml)")
        ok = False
    log(f"device: {cfg.device} | seeds: {cfg.seeds} | slice: "
        f"{cfg.slice or 'off'} | out: {cfg.out}")
    if not ok:
        raise SystemExit("dry-run found missing inputs — see above")
    log("dry-run OK")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--device", choices=["auto", "mps", "cpu"], default="auto")
    ap.add_argument("--out", default=str(ROOT / "results" / "scgpt_zeroshot.json"))
    ap.add_argument("--force", action="store_true", help="re-run completed seeds")
    ap.add_argument("--slice", type=int, default=0,
                    help="cap cells (smoke runs; 0 = full)")
    ap.add_argument("--dry-run", action="store_true",
                    help="check inputs + vocab coverage, no model load")
    args = ap.parse_args()

    cfg = RunConfig(seeds=args.seeds,
                    device=resolve_device(args.device, allow_unresolved=args.dry_run),
                    out=Path(args.out), force=args.force, slice=args.slice)

    log(f"config: seeds={cfg.seeds} device={cfg.device} "
        f"slice={cfg.slice or 'off'} out={cfg.out}")

    if args.dry_run:
        dry_run(cfg)
        return

    state = load_state(cfg.out)
    state["config"] = {
        "seed": SEED, "device": cfg.device, "seeds": cfg.seeds,
        "slice": cfg.slice,
        "input": str(H5AD_GOLDEN.relative_to(ROOT)),
        "versions": {"python": platform.python_version()},
        "machine": platform.node(),
        "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    import torch  # real run only
    import scgpt  # noqa: F401
    state["config"]["versions"].update({
        "torch": torch.__version__,
        "scgpt": importlib.metadata.version("scgpt"),
        "torchtext": importlib.metadata.version("torchtext"),
        "numpy": importlib.metadata.version("numpy"),
        "anndata": importlib.metadata.version("anndata"),
    })
    save_state(state, cfg.out)

    data = load_data(cfg.slice)
    log(f"loaded {H5AD_GOLDEN.name}: {data['rna'].shape[0]} cells, "
        f"{len(set(data['y']))} label classes, {len(set(data['donors']))} donors, "
        f"{len(data['rna_names'])} RNA genes ({data['unmapped']} unmapped)")

    run_row(cfg, state, data)

    log(f"wrote {len(state['rows'])} rows to {cfg.out}")


if __name__ == "__main__":
    main()