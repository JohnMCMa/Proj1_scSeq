#!/usr/bin/env python3
"""Geneformer fine-tune calibration (docs/GF_FINETUNE_SPEC.md §7, P0 analogue).

Why this exists: the GF_FINETUNE_SPEC §7 budget extrapolates per-epoch wall
time from a tiny fine-tune (300 cells, 1 seed) to the real run
(1,565 train cells x 10 epochs x 5 seeds x 3 rows, linear in cells — the
`scripts/calibrate_mps.py` discipline). It also answers the spec §9
MPS-determinism question that decides the real run's default device: the
same finetune is run twice per variant on MPS with the same seed and the
predict_proba outputs are compared (max |diff|); any drift > 0 means the
real run should default to CPU.

What it measures, per variant (head / partial / full) x device:
  * model-load wall time (first adapter call — paid once per (row, seed) in
    the real run, since the driver builds a fresh adapter per row/seed)
  * finetune wall time (epochs=10 recipe) -> s/epoch
  * peak RSS (process)
  * extrapolated real-run budget: load + ft x (1565/cells), x 5 seeds
  * MPS drift check (MPS rows only): two same-seed finetunes -> max |Δp|

Slices: the first `--cells` cells of the committed golden fixture (same
loader as the real driver — `run_gf_finetune.load_data`), so this calibrates
the exact data path the real run uses.

Usage (`.venv-ml`):
    ./.venv-ml/bin/python scripts/calibrate_gf.py [--epochs 10] [--cells 300]

Output: results/calibration_gf.json (gitignored; numbers transcribed into
docs/GF_FINETUNE_SPEC.md §7.1).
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
sys.path.insert(0, str(ROOT / "scripts"))

from scseqfm.config import SEED  # noqa: E402
from scseqfm.models.geneformer import GeneformerAdapter  # noqa: E402
from run_gf_finetune import load_data  # noqa: E402

# Real-run train cells per seed (golden fixture, donor_split test_fraction=0.2:
# the test side varies by seed — 436–648 test cells; 1,565 is the largest train
# split (seeds 20200210/20200212). This constant is a scaling reference for the
# tiny calibration run, not an assertion; the driver records n_train per seed,
# so a fixture change shows up as a mismatch here, not silently).
REAL_TRAIN_CELLS = 1565
REAL_SEEDS = 5
REAL_ROWS = ("G1", "G2", "G3")


def _rss_mb() -> float:
    """Peak RSS of this process in MB (macOS: ru_maxrss is bytes; Linux: KB)."""
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return raw / 1e6 if sys.platform == "darwin" else raw / 1024


def _time_finetune(variant: str, device: str, rna: np.ndarray,
                    rna_names: list, y: np.ndarray, epochs: int) -> dict:
    """One timed finetune on a fresh adapter (the driver's per-(row, seed)
    pattern). Returns load/finetune wall times, s/epoch, peak RSS."""
    ad = GeneformerAdapter(device=device)
    t0 = time.time()
    ad.fit(rna, var_names=rna_names)          # loads checkpoint + dicts
    load_s = time.time() - t0
    t1 = time.time()
    ad.finetune(rna, y, var_names=rna_names, variant=variant,
                n_layers=4, epochs=epochs)
    ft_s = time.time() - t1
    return {
        "variant": variant,
        "device": device,
        "load_s": round(load_s, 2),
        "finetune_s": round(ft_s, 2),
        "s_per_epoch": round(ft_s / epochs, 3),
        "rss_peak_mb": round(_rss_mb(), 1),
    }


def _mps_drift_check(variant: str, rna: np.ndarray, rna_names: list,
                     y: np.ndarray, epochs: int) -> dict:
    """Two same-seed finetunes on MPS -> max |Δp| of predict_proba.
    0.0 = bit-identical (MPS deterministic for this variant)."""
    probs = []
    for _ in range(2):
        ad = GeneformerAdapter(device="mps")
        ad.fit(rna, var_names=rna_names)
        ad.finetune(rna, y, var_names=rna_names, variant=variant,
                    n_layers=4, epochs=epochs, seed=SEED)
        probs.append(ad.predict_proba(rna, var_names=rna_names))
    d = float(np.abs(probs[0] - probs[1]).max())
    return {"variant": variant, "device": "mps", "max_abs_prob_diff": d,
            "bit_identical": bool(d == 0.0)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--cells", type=int, default=300)
    ap.add_argument("--out", default=str(ROOT / "results/calibration_gf.json"))
    args = ap.parse_args()

    import torch

    mps_ok = bool(torch.backends.mps.is_available())
    data = load_data(args.cells)
    rna, rna_names, y = data["rna"], data["rna_names"], data["y"]
    print(f"slice: {rna.shape[0]} cells x {rna.shape[1]} genes, "
          f"{len(set(y))} classes | torch {torch.__version__} | "
          f"MPS {'available' if mps_ok else 'UNAVAILABLE'}")

    rows = []
    for variant in ("head", "partial", "full"):
        for device in (["cpu", "mps"] if mps_ok else ["cpu"]):
            r = _time_finetune(variant, device, rna, rna_names, y, args.epochs)
            scale = REAL_TRAIN_CELLS / rna.shape[0]
            per_seed = r["load_s"] + r["finetune_s"] * scale
            r["extrapolated_per_seed_s"] = round(per_seed, 1)
            r["extrapolated_row_s"] = round(per_seed * REAL_SEEDS, 1)
            rows.append(r)
            print(json.dumps(r))

    drift = []
    if mps_ok:
        for variant in ("head", "partial", "full"):
            d = _mps_drift_check(variant, rna, rna_names, y, args.epochs)
            drift.append(d)
            print(json.dumps(d))

    payload = {
        "seed": SEED,
        "torch": torch.__version__,
        "mps_available": mps_ok,
        "cells_per_slice": rna.shape[0],
        "epochs_timed": args.epochs,
        "real_run_basis": {
            "train_cells_per_seed": REAL_TRAIN_CELLS,
            "seeds": REAL_SEEDS,
            "rows": list(REAL_ROWS),
            "scaling": "linear in cells (calibrate_mps.py discipline); "
                       "load_s is a fixed per-adapter cost (fresh adapter "
                       "per row/seed in the driver)",
        },
        "rows": rows,
        "mps_drift": drift,
    }
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, indent=2))
    print(f"\nwrote {p}")


if __name__ == "__main__":
    main()
