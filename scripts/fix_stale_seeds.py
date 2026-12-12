#!/usr/bin/env python3
"""Prune stale smoke-run seeds from results/transfer.json.

A previous `--slice 300` smoke run recorded seed 20200208 (and any other sliced
seed) for the scVI/totalVI golden rows directly into results/transfer.json. The
resumed full run (slice=0) skips those seeds because `seed_done` is True, so the
300-cell numbers persist alongside the correct 2,001-cell seeds and contaminate
the stored per-row means (WRITUP failure log; AGENTS.md policy 2/3).

This tool deletes every seed whose split total cell count differs from its
target's expected fixture size (detected data-driven as the per-target mode, the
same logic `scripts/transcribe_transfer.py` uses to flag them). After pruning,
re-running the affected rows at full size recomputes ONLY the deleted seeds —
`run_transfer.run_row` skips seeds still present and recomputes the missing ones.

It is pure JSON surgery (no torch, no GPU): safe to run in the plain `.venv`.
RUN IT ONLY AFTER the overnight run has finished — editing transfer.json while
run_transfer.py is writing it will be overwritten by the next save_state.

Usage:
  ./.venv/bin/python scripts/fix_stale_seeds.py --dry-run     # report only
  ./.venv/bin/python scripts/fix_stale_seeds.py                # prune + backup
  ./.venv/bin/python scripts/fix_stale_seeds.py --in results/transfer.json

After pruning, re-run the affected rows (user-launched, MPS):
  ./.venv-ml/bin/python scripts/run_transfer.py --rows <rows> --seeds 5 --device mps
The tool prints the exact command for the rows it pruned.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

# Reuse the exact anomaly-detection logic from the transcription tool so the two
# never disagree about what is "stale".
from transcribe_transfer import expected_totals, find_anomalies  # noqa: E402


def prune(state: dict, anomalies: list) -> tuple:
    """Remove anomalous seeds in place. Returns (rows_touched, n_removed)."""
    by_row: dict = defaultdict(list)
    for a in anomalies:
        by_row[a["row"]].append(a["seed"])
    removed = 0
    for rec in state.get("rows", []):
        stale = set(by_row.get(rec["row"], set()))
        if not stale:
            continue
        before = len(rec.get("seeds", []))
        rec["seeds"] = [s for s in rec.get("seeds", []) if s["seed"] not in stale]
        removed += before - len(rec["seeds"])
    return sorted(by_row, key=lambda r: (len(r), r)), removed


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--in", dest="inp", default=str(ROOT / "results/transfer.json"))
    ap.add_argument("--dry-run", action="store_true",
                    help="report what would be pruned; do not write")
    ap.add_argument("--no-backup", action="store_true",
                    help="skip writing the .bak copy")
    args = ap.parse_args()

    path = Path(args.inp)
    if not path.exists():
        sys.exit(f"error: {path} not found")
    state = json.loads(path.read_text())

    exp = expected_totals(state)
    anomalies = find_anomalies(state, exp)
    if not anomalies:
        print("No anomalous seeds — transfer.json is clean. Nothing to do.")
        return

    rows_touched, removed = prune(state, anomalies)

    print(f"Anomalous seeds found: {len(anomalies)} across rows {rows_touched}")
    for a in sorted(anomalies, key=lambda x: (len(x['row']), x['row'])):
        print(f"  {a['row']:4} seed={a['seed']} total={a['total']} "
              f"(expected {a['expected']})")

    if args.dry_run:
        print(f"\n[DRY-RUN] would remove {removed} seed(s); file NOT modified.")
        print(f"Rows to re-run afterwards: {','.join(rows_touched)}")
        return

    if not args.no_backup:
        bak = path.with_suffix(path.suffix + ".bak")
        shutil.copy2(path, bak)
        print(f"\nBacked up original to {bak}")

    path.write_text(json.dumps(state, indent=2))
    print(f"Pruned {removed} stale seed(s) from {path}.")
    print(f"\nNext step — re-run the affected rows at full size (user-launched, MPS):")
    print(f"  ./.venv-ml/bin/python scripts/run_transfer.py "
          f"--rows {','.join(rows_touched)} --seeds 5 --device mps")
    print("This recomputes ONLY the pruned seeds (20200208); the remaining seeds "
          "are skipped as already-done.")


if __name__ == "__main__":
    main()
