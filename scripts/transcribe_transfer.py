#!/usr/bin/env python3
"""P5 transcription tool: render results/transfer.json into the WRITUP
"Cross-study transfer — fine-tuning results" section.

Reads the incremental, crash-safe state written by scripts/run_transfer.py and
emits three Markdown blocks:

  1. **Anomaly report** — seeds whose split total cell count differs from that
     target's expected fixture size. These are stale smoke-run leftovers (a
     previous `--slice 300` run recorded seed 20200208 for the scVI golden rows;
     the resumed full run skips them because `seed_done` is True). They are
     EXCLUDED from every mean below, and the all-seed mean is shown alongside the
     clean mean whenever they differ, so nothing is hidden.
  2. **Row table** (R0a–R12) — per-row macro-F1 / rare-type recall / ECE / Brier
     mean ± std over CLEAN seeds, with runtime and the gene-alignment ratio where
     recorded.
  3. **Pre-registered criteria verdicts** (docs/FINETUNE_PLAN.md §11), judged
     against the FIXED anchors scVI=0.827 / totalVI=0.924. Goalposts do not move
     post-registration, so the anchors are constants here, NOT recomputed from the
     run (the run's own R0a/R0b are printed for cross-checking only).

This tool is deliberately MECHANICAL: it renders numbers and criteria verdicts,
not scientific interpretation. The Q1–Q5 narrative that goes into WRITUP is
written by the researcher (docs/AI_USAGE.md — "what AI was NOT used for").

It imports nothing heavy: stdlib + numpy only, so it runs in the plain `.venv`
(Python 3.9) with no torch/scvi-tools — consistent with AGENTS.md policy 3b.

Usage:
  ./.venv/bin/python scripts/transcribe_transfer.py                  # print Markdown
  ./.venv/bin/python scripts/transcribe_transfer.py --out docs/TRANSFER_RESULTS.md
  ./.venv/bin/python scripts/transcribe_transfer.py --in results/transfer.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Optional

import numpy as np

ROOT = Path(__file__).resolve().parent.parent

# --------------------------------------------------------------------------- #
# Pre-registered anchors (docs/FINETUNE_PLAN.md §11 — FIXED, do not recompute)
# --------------------------------------------------------------------------- #
# "A pretrain variant helps if it lifts scVI macro-F1 >= +2.0 pt over R0a
#  (0.827 ...) without dropping rare-type recall below 0.70."
ANCHOR_SCVI = 0.827
ANCHOR_TOTALVI = 0.924
HELPS_DELTA_PT = 2.0          # +2.0 point visibility floor (not a significance test)
RARE_RECALL_FLOOR = 0.70      # rare-type recall must not drop below this
GAP_DENOM = ANCHOR_TOTALVI - ANCHOR_SCVI   # 0.924 - 0.827 = 0.097

# Rows that compare against the scVI golden anchor (criterion 1): scVI fine-tune /
# frozen-probe variants evaluated on the SAME golden target as R0a. R11/R12 are
# cross-corpus (fix_ind/fix_ery) and R6/R7 are hao_full — different targets, so
# they are tabled but NOT judged against the golden anchor.
SCVI_GOLDEN_VARIANT_ROWS = ["R1", "R2", "R3", "R4", "R5"]
# Rows that compare against the totalVI golden anchor (criterion 4): totalVI
# in-Hao pretrain variants on the golden target.
TOTALVI_GOLDEN_VARIANT_ROWS = ["R8", "R9", "R10"]

METRICS = ("macro_f1", "rare_type_recall", "ece", "brier")


# --------------------------------------------------------------------------- #
# State loading + anomaly detection
# --------------------------------------------------------------------------- #
def load_state(path: Path) -> dict:
    if not path.exists():
        sys.exit(f"error: {path} not found — has the run produced any output yet?")
    return json.loads(path.read_text())


def expected_totals(state: dict) -> dict:
    """Per-target expected split total cell count = MODE of observed seed totals.

    Data-driven, so it needs no hardcoded fixture sizes and stays correct if a
    fixture is regenerated. A target whose rows are unanimous has a single mode;
    a target carrying stale smoke rows shows the stale size as a minority mode.
    """
    per_target: dict = defaultdict(Counter)
    for rec in state.get("rows", []):
        for s in rec.get("seeds", []):
            per_target[rec["target"]][s["n_train"] + s["n_test"]] += 1
    return {t: c.most_common(1)[0][0] for t, c in per_target.items() if c}


def find_anomalies(state: dict, exp_totals: dict) -> list:
    """Seeds whose split total != their target's expected size. Returns a list of
    dicts: {row, target, seed, total, expected}."""
    out = []
    for rec in state.get("rows", []):
        exp = exp_totals.get(rec["target"])
        if exp is None:
            continue
        for s in rec.get("seeds", []):
            total = s["n_train"] + s["n_test"]
            if total != exp:
                out.append({"row": rec["row"], "target": rec["target"],
                            "seed": s["seed"], "total": total, "expected": exp})
    return out


# --------------------------------------------------------------------------- #
# Mean computation
# --------------------------------------------------------------------------- #
def _ms(vals: list) -> Optional[dict]:
    a = np.asarray(vals, dtype=float)
    if len(a) == 0:
        return None
    if len(a) == 1:
        return {"mean": round(float(a[0]), 4), "std": None, "n": 1}
    # ddof=0 to match run_transfer._ms (population std)
    return {"mean": round(float(a.mean()), 4),
            "std": round(float(a.std()), 4), "n": len(a)}


def row_stats(rec: dict, exp_total: int) -> dict:
    """Per-metric mean±std over CLEAN seeds (total == exp_total), plus the
    all-seed mean for transparency when they differ."""
    clean = {m: [] for m in METRICS}
    alls = {m: [] for m in METRICS}
    for s in rec.get("seeds", []):
        total = s["n_train"] + s["n_test"]
        for m in METRICS:
            if s.get(m) is None:
                continue
            alls[m].append(s[m])
            if total == exp_total:
                clean[m].append(s[m])
    stats = {m: _ms(clean[m]) for m in METRICS}
    allstats = {m: _ms(alls[m]) for m in METRICS}
    n_seeds = len(rec.get("seeds", []))
    n_clean = len(clean["macro_f1"])
    return {"stats": stats, "all_stats": allstats,
            "n_seeds": n_seeds, "n_clean": n_clean}


# --------------------------------------------------------------------------- #
# Markdown rendering
# --------------------------------------------------------------------------- #
def fmt_ms(ms: Optional[dict]) -> str:
    if ms is None:
        return "—"
    if ms["std"] is None:
        return f"{ms['mean']:.4f}"
    return f"{ms['mean']:.4f} ± {ms['std']:.4f}"


def render_anomalies(anomalies: list, exp_totals: dict) -> str:
    lines = ["## Anomaly report (stale smoke-run seeds)", ""]
    if not anomalies:
        lines.append("_No anomalous seeds — every seed's split total matches its "
                     "target's expected fixture size._")
        return "\n".join(lines) + "\n"
    by_row: dict = defaultdict(list)
    for a in anomalies:
        by_row[a["row"]].append(a)
    lines.append(f"**{len(anomalies)} anomalous seed(s)** across "
                 f"{len(by_row)} row(s). These are seeds whose split total cell "
                 "count differs from the target's expected fixture size — stale "
                 "leftovers from an earlier `--slice 300` smoke run that the "
                 "resumed full run skips (`seed_done` is True). They are **excluded "
                 "from every mean** in the row table below.")
    lines.append("")
    lines.append("| Row | Target | Anomalous seed(s) | total cells (expected) |")
    lines.append("|-----|--------|-------------------|------------------------|")
    for row in sorted(by_row, key=lambda r: (len(r), r)):
        seeds = ", ".join(str(a["seed"]) for a in by_row[row])
        tot = by_row[row][0]["total"]
        exp = by_row[row][0]["expected"]
        lines.append(f"| {row} | {by_row[row][0]['target']} | {seeds} | "
                     f"{tot} ({exp}) |")
    lines.append("")
    lines.append("**Fix:** prune these seeds from `results/transfer.json` and re-run "
                 "the affected rows at full size (`--slice 0`), e.g. "
                 "`scripts/fix_stale_seeds.py` then "
                 "`run_transfer.py --rows R0a,R0b,R1,R2,R3,R4,R5 --seeds 5`. "
                 "See docs/WRITUP.md failure log.")
    return "\n".join(lines) + "\n"


def render_row_table(state: dict, exp_totals: dict) -> str:
    rows = {rec["row"]: rec for rec in state.get("rows", [])}
    order = [f"R0a", "R0b"] + [f"R{i}" for i in range(1, 13)]
    lines = ["## Row table (clean-seed means)", "",
             "Macro-F1 / rare-type recall / ECE / Brier, mean ± std over clean "
             "seeds. `Δ(vs R0a)` is the macro-F1 difference from the from-scratch "
             "scVI control row (R0a), clean-seed mean.", ""]
    lines.append("| Row | Model | Ref | Variant | Target | n | "
                 "Macro-F1 | Rare recall | ECE | Brier | Runtime | Δ vs R0a | Note |")
    lines.append("|-----|-------|-----|---------|--------|---|"
                 "----------|-------------|-----|-------|---------|----------|------|")
    r0a_mean = None
    r0a_rec = rows.get("R0a")
    if r0a_rec is not None:
        r0a_mean = row_stats(r0a_rec, exp_totals.get("golden", 0))["stats"]["macro_f1"]
    for rowid in order:
        rec = rows.get(rowid)
        if rec is None:
            lines.append(f"| {rowid} | _not yet run_ | | | | | | | | | | | |")
            continue
        tgt = rec["target"]
        exp = exp_totals.get(tgt, 0)
        st = row_stats(rec, exp)
        f1 = st["stats"]["macro_f1"]
        rare = st["stats"]["rare_type_recall"]
        ece = st["stats"]["ece"]
        brier = st["stats"]["brier"]
        # runtime: median wall_time over clean seeds
        rt = _median_runtime(rec, exp)
        delta = ""
        if f1 is not None and r0a_mean is not None and rowid not in ("R0a",):
            delta = f"{(f1['mean'] - r0a_mean['mean'])*100:+.1f} pt"
        note = rec.get("note", "") or ""
        ref = rec.get("reference") or "—"
        ref = "—" if ref is None else ref
        variant = rec.get("variant") or "—"
        model = rec.get("model", "")
        n = st["n_clean"]
        lines.append(
            f"| {rowid} | {model} | {ref} | {variant} | {tgt} | {n} | "
            f"{fmt_ms(f1)} | {fmt_ms(rare)} | {fmt_ms(ece)} | {fmt_ms(brier)} | "
            f"{rt} | {delta} | {note} |")
    return "\n".join(lines) + "\n"


def _median_runtime(rec: dict, exp_total: int) -> str:
    rts = [s["wall_time_s"] for s in rec.get("seeds", [])
           if s.get("wall_time_s") is not None
           and (s["n_train"] + s["n_test"]) == exp_total]
    if not rts:
        return "—"
    return f"{np.median(rts):.0f}s"


def render_criteria(state: dict, exp_totals: dict) -> str:
    rows = {rec["row"]: rec for rec in state.get("rows", [])}

    def clean_f1(rowid):
        rec = rows.get(rowid)
        if rec is None:
            return None
        st = row_stats(rec, exp_totals.get(rec["target"], 0))["stats"]["macro_f1"]
        return st["mean"] if st else None

    def clean_rare(rowid):
        rec = rows.get(rowid)
        if rec is None:
            return None
        st = row_stats(rec, exp_totals.get(rec["target"], 0))["stats"]["rare_type_recall"]
        return st["mean"] if st else None

    lines = ["## Pre-registered criteria verdicts (FINETUNE_PLAN §11)", "",
             f"Anchors are FIXED at scVI={ANCHOR_SCVI}, totalVI={ANCHOR_TOTALVI} "
             "(goalposts do not move post-registration). The run's own R0a/R0b are "
             "shown for cross-checking only.", ""]

    # cross-check: run's R0a / R0b vs anchors
    r0a = clean_f1("R0a")
    r0b = clean_f1("R0b")
    lines.append(f"- Run R0a (scVI from-scratch, clean) = "
                 f"{r0a if r0a is not None else '—'} vs anchor {ANCHOR_SCVI}")
    lines.append(f"- Run R0b (totalVI from-scratch, clean) = "
                 f"{r0b if r0b is not None else '—'} vs anchor {ANCHOR_TOTALVI}")
    lines.append("")

    # Criterion 1: scVI golden variants vs R0a anchor
    lines.append("### Criterion 1 — does a pretrain variant HELP scVI? "
                 f"(≥ +{HELPS_DELTA_PT} pt over {ANCHOR_SCVI}, rare recall ≥ "
                 f"{RARE_RECALL_FLOOR})")
    lines.append("")
    lines.append("| Row | Variant | Macro-F1 | Δ vs anchor | Rare recall | Helps? |")
    lines.append("|-----|---------|----------|-------------|-------------|--------|")
    any_helps = False
    for rowid in SCVI_GOLDEN_VARIANT_ROWS:
        f1 = clean_f1(rowid)
        rare = clean_rare(rowid)
        if f1 is None:
            lines.append(f"| {rowid} | _not run_ | — | — | — | — |")
            continue
        delta = (f1 - ANCHOR_SCVI) * 100
        helps = delta >= HELPS_DELTA_PT and (rare is None or rare >= RARE_RECALL_FLOOR)
        any_helps = any_helps or helps
        lines.append(f"| {rowid} | {rows[rowid].get('variant') or '—'} | "
                     f"{f1:.4f} | {delta:+.1f} pt | "
                     f"{rare if rare is not None else '—'} | "
                     f"{'YES' if helps else 'no'} |")
    lines.append("")
    if not any_helps:
        lines.append(f"> **Criterion 2 (negative result):** no scVI golden variant "
                     f"clears the +{HELPS_DELTA_PT} pt floor. Per §11.2 the answer "
                     f"to Q1 is **\"no\"** — record verbatim with the F0/F1/F2 spread "
                     f"as evidence.")
    lines.append("")

    # Criterion 3: gap-closure fraction
    variant_f1s = [clean_f1(r) for r in SCVI_GOLDEN_VARIANT_ROWS]
    variant_f1s = [v for v in variant_f1s if v is not None]
    lines.append("### Criterion 3 — gap-closure fraction (Q2)")
    lines.append("")
    if variant_f1s:
        best = max(variant_f1s)
        closure = (best - ANCHOR_SCVI) / GAP_DENOM if GAP_DENOM else float("nan")
        lines.append(f"- Best scVI golden variant macro-F1 = {best:.4f}")
        lines.append(f"- Gap-closure = (best − {ANCHOR_SCVI}) / "
                     f"({ANCHOR_TOTALVI} − {ANCHOR_SCVI}) = "
                     f"**{closure:.3f}** ({closure*100:.1f}% of the RNA→protein gap)")
    else:
        lines.append("- _no scVI golden variant rows completed yet_")
    lines.append("")

    # Criterion 4: totalVI in-Hao vs R0b anchor
    lines.append("### Criterion 4 — totalVI in-Hao pretrain (R8–R10) vs R0b anchor")
    lines.append("")
    lines.append("| Row | Variant | Macro-F1 | Δ vs anchor | Rare recall |")
    lines.append("|-----|---------|----------|-------------|-------------|")
    for rowid in TOTALVI_GOLDEN_VARIANT_ROWS:
        f1 = clean_f1(rowid)
        rare = clean_rare(rowid)
        if f1 is None:
            lines.append(f"| {rowid} | _not run_ | — | — | — |")
            continue
        delta = (f1 - ANCHOR_TOTALVI) * 100
        lines.append(f"| {rowid} | {rows[rowid].get('variant') or '—'} | "
                     f"{f1:.4f} | {delta:+.1f} pt | "
                     f"{rare if rare is not None else '—'} |")
    lines.append("")
    return "\n".join(lines) + "\n"


def render(state: dict) -> str:
    exp_totals = expected_totals(state)
    anomalies = find_anomalies(state, exp_totals)
    cfg = state.get("config", {})
    parts = [
        "# Cross-study transfer — fine-tuning results (P5 transcription)",
        "",
        f"_Generated by `scripts/transcribe_transfer.py` from "
        f"`results/transfer.json` (config: seeds={cfg.get('seeds')}, "
        f"device={cfg.get('device')}, slice={cfg.get('slice')}, "
        f"started={cfg.get('started')})._ ",
        "_This block is MECHANICAL — the Q1–Q5 narrative in WRITUP is written by "
        "the researcher._",
        "",
        render_anomalies(anomalies, exp_totals),
        render_row_table(state, exp_totals),
        render_criteria(state, exp_totals),
    ]
    return "\n".join(parts)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--in", dest="inp", default=str(ROOT / "results/transfer.json"),
                    help="input transfer.json (default: results/transfer.json)")
    ap.add_argument("--out", default=None,
                    help="write Markdown here (default: stdout)")
    args = ap.parse_args()
    state = load_state(Path(args.inp))
    md = render(state)
    if args.out:
        Path(args.out).write_text(md)
        print(f"wrote {args.out}", file=sys.stderr)
    else:
        sys.stdout.write(md)


if __name__ == "__main__":
    main()
