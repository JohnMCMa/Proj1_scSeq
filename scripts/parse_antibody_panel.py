#!/usr/bin/env python3
"""Parse the GSE164378 antibody/HTO panel XLSX into a normalized golden fixture.

The XLSX ("228 antibody panel (3')") uses UNDERSCORE naming (CD3_1, CD4_2,
CD56_1, CD45_2); the GEO ADT features file (GSM5008738) uses HYPHEN naming
(CD3-1, CD4-2, CD56-1, CD45-2). Same antibodies, different separator. This
script normalizes both to a single canonical form and emits a golden fixture
recording the authoritative panel (protein, specificity, clone, Ensembl ID) so
the gating scheme's PREFERRED_CLONES can be validated against it.

Usage:
    python scripts/parse_antibody_panel.py \
        --xlsx data/raw/GSE164378_Antibody_HTO_info.xlsx \
        --out tests/golden/antibody_panel_228.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path


def normalize_name(name: str) -> str:
    """Canonical form: lowercase, hyphens/underscores -> single hyphen.

    CD3_1 / CD3-1 / cd3_1 -> cd3-1. This is the separator-insensitive key used
    to cross-reference the XLSX panel against the GEO ADT features file.
    """
    return re.sub(r"[-_]+", "-", name.strip().lower())


def parse_panel(xlsx_path: Path) -> list[dict]:
    import openpyxl

    wb = openpyxl.load_workbook(xlsx_path, read_only=True)
    ws = wb["228 antibody panel (3')"]
    rows = list(ws.iter_rows(values_only=True))
    header = [str(h) if h is not None else "" for h in rows[0]]
    idx = {h: i for i, h in enumerate(header)}
    panel = []
    for r in rows[1:]:
        if r is None or r[0] is None:
            continue
        protein = str(r[idx.get("#protein", 0)] or "")
        if not protein:
            continue
        panel.append({
            "protein": protein,
            "normalized": normalize_name(protein),
            "specificity": str(r[idx["Specificity"]] or "") if "Specificity" in idx else "",
            "clone": str(r[idx["Clone"]] or "") if "Clone" in idx else "",
            "ensembl": str(r[idx["Ensembl Gene Id"]] or "") if "Ensembl Gene Id" in idx else "",
        })
    return panel


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--xlsx", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    panel = parse_panel(Path(args.xlsx))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as fh:
        json.dump(panel, fh, indent=1, sort_keys=True)
    print(f"Wrote {len(panel)} antibody entries to {out}")
    # sanity: report separator-normalization collisions
    by_norm: dict[str, list[str]] = {}
    for p in panel:
        by_norm.setdefault(p["normalized"], []).append(p["protein"])
    collisions = {k: v for k, v in by_norm.items() if len(v) > 1}
    if collisions:
        print(f"WARNING: {len(collisions)} normalized-name collisions (different proteins "
              f"mapping to the same normalized key):")
        for k, v in list(collisions.items())[:10]:
            print(f"  {k}: {v}")
    else:
        print("No normalized-name collisions.")


if __name__ == "__main__":
    main()