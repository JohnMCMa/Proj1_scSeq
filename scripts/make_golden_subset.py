#!/usr/bin/env python3
"""Select the golden-dataset subset from the curated Hao et al. multimodal object.

Selection policy (project decisions, 2026-12-09):
  * ~2,000 cells total.
  * Stratified by the AUTHOR's labels (``celltype.l1``) x ``donor_id`` — NOT by
    our gating (that would be circular: scoring the gating against labels the
    gating produced). Our gating is applied afterwards as a secondary check and
    its no-call counts are reported, not used for selection.
  * Rare l1 classes (support < 5% of the source) are oversampled to a floor so
    rare-type recall is testable; common classes are sampled proportionally.
  * Deterministic: seed = scseqfm.config.SEED (20200208).

Outputs:
  * ``tests/golden/hao_subset_ci.h5ad``        — COMMITTED. ~2,000 cells;
    var = 228 ADT channels + RNA genes whose PROTEIN is measured (the panel
    XLSX's Ensembl IDs, ~200 genes). The Ensembl-keyed shared gene space
    (Hao ∩ Eryilmaz ∩ Indonesia) is ~20,073 genes — essentially all of Hao's —
    so restricting to it would not shrink the fixture; the antibody-target gene
    set is the principled small choice and is exactly the headline comparison
    set (RNA vs protein for measured targets).
  * ``data/curated/hao_subset_full.h5ad``      — LOCAL-ONLY (gitignored).
    Same cells, all 20,492 features.
  * ``tests/golden/hao_subset_selection.csv``  — COMMITTED. Selected barcodes
    + strata (reproducibility record for the local full subset).

Usage:
    python scripts/make_golden_subset.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from scseqfm.config import SEED  # noqa: E402

RARE_FRACTION = 0.05      # l1 classes below this share of source are "rare"
RARE_FLOOR = 200          # minimum cells per rare class in the subset
TOTAL_CELLS = 2000
ADT_MODALITY = "adt"


def _norm(name: str) -> str:
    import re
    return re.sub(r"[-_]+", "-", str(name).strip().lower())


def select_cells(merged, seed: int = SEED) -> pd.DataFrame:
    """Return a DataFrame of selected barcodes with stratum columns."""
    obs = merged.obs
    l1 = obs["celltype.l1"].astype(str)
    donor = obs["donor_id"].astype(str)
    barcodes = obs.index.astype(str)

    counts = l1.value_counts()
    total = int(counts.sum())
    rare_classes = [c for c in counts.index if counts[c] / total < RARE_FRACTION]

    rng = np.random.default_rng(seed)
    selected: list[str] = []

    # rare classes: floor per class, spread across donors proportionally
    for cls in sorted(rare_classes):
        cls_bc = barcodes[l1 == cls].to_numpy()
        n = min(RARE_FLOOR, len(cls_bc))
        if n < len(cls_bc):
            idx = rng.permutation(len(cls_bc))[:n]
        else:
            idx = np.arange(len(cls_bc))
        selected.extend(cls_bc[idx].tolist())

    # common classes: proportional to source share of the remaining budget
    remaining = TOTAL_CELLS - len(selected)
    common = [c for c in counts.index if c not in rare_classes]
    common_total = int(sum(counts[c] for c in common))
    for cls in sorted(common):
        n = int(round(remaining * counts[cls] / common_total))
        cls_bc = barcodes[l1 == cls].to_numpy()
        n = min(n, len(cls_bc))
        idx = rng.permutation(len(cls_bc))[:n]
        selected.extend(cls_bc[idx].tolist())

    sel = pd.DataFrame({"barcode": selected})
    sel["donor_id"] = donor.reindex(sel["barcode"]).astype(str).values
    sel["celltype_l1"] = l1.reindex(sel["barcode"]).astype(str).values
    sel["stratum"] = sel["donor_id"] + "|" + sel["celltype_l1"]
    return sel


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--merged", default=str(ROOT / "data/curated/hao2021_pbmc_multimodal.h5ad"))
    ap.add_argument("--eryilmaz", default=str(ROOT / "data/curated/cellxgene_eryilmaz_vaccine_pbmc.h5ad"))
    ap.add_argument("--indonesia", default=str(ROOT / "data/curated/cellxgene_indonesia_pbmc.h5ad"))
    ap.add_argument("--ci-out", default=str(ROOT / "tests/golden/hao_subset_ci.h5ad"))
    ap.add_argument("--full-out", default=str(ROOT / "data/curated/hao_subset_full.h5ad"))
    ap.add_argument("--selection-out", default=str(ROOT / "tests/golden/hao_subset_selection.csv"))
    args = ap.parse_args()

    import anndata as ad

    merged = ad.read_h5ad(args.merged)
    print(f"loaded merged: {merged.shape}")

    sel = select_cells(merged)
    print(f"selected {len(sel)} cells across {sel['stratum'].nunique()} strata "
          f"({sel['donor_id'].nunique()} donors, {sel['celltype_l1'].nunique()} l1 classes)")
    print("per-class counts:")
    print(sel["celltype_l1"].value_counts().to_string())

    sel_path = Path(args.selection_out)
    sel_path.parent.mkdir(parents=True, exist_ok=True)
    sel.to_csv(sel_path, index=False)
    print(f"wrote selection record: {sel_path} ({sel_path.stat().st_size} bytes)")

    # ---- full subset (local-only): all features ----
    full = merged[sel["barcode"].tolist()].copy()
    Path(args.full_out).parent.mkdir(parents=True, exist_ok=True)
    full.write_h5ad(args.full_out)
    print(f"wrote full subset: {args.full_out} ({Path(args.full_out).stat().st_size/1e6:.1f} MB)")

    # ---- CI subset (committed): ADT channels + antibody-target RNA genes ----
    # The Ensembl-keyed shared gene space (Hao ∩ Eryilmaz ∩ Indonesia) is
    # ~20,073 genes — essentially ALL of Hao's genes — so restricting to it
    # would not shrink the fixture (41.5 MB, same as the local full subset).
    # The principled small gene set is the genes whose PROTEIN is measured:
    # the panel XLSX's "Ensembl Gene Id" column gives ~200 ENSG targets. That
    # keeps the committed fixture a few MB and is exactly the comparison set
    # for the headline question (RNA vs protein for measured targets).
    sys.path.insert(0, str(ROOT / "scripts"))
    from parse_antibody_panel import parse_panel
    xlsx = ROOT / "data/raw/GSE164378_Antibody_HTO_info.xlsx"
    panel = parse_panel(xlsx) if xlsx.exists() else []
    target_ensg = set()
    for p in panel:
        for e in str(p.get("ensembl", "")).split(","):
            e = e.strip()
            if e.startswith("ENSG"):
                target_ensg.add(e)
    merged_genes = merged.var_names.astype(str)
    is_adt = merged.var["modality"].astype(str) == ADT_MODALITY
    adt_names = merged_genes[is_adt.to_numpy()]
    rna_names = set(merged_genes[~is_adt.to_numpy()])
    target_rna = sorted(target_ensg & rna_names)
    print(f"antibody-target ENSG genes present in Hao RNA: {len(target_rna)} "
          f"(of {len(target_ensg)} panel targets)")

    keep_var = np.array(list(adt_names) + target_rna)
    ci = merged[sel["barcode"].tolist(), keep_var].copy()
    Path(args.ci_out).parent.mkdir(parents=True, exist_ok=True)
    ci.write_h5ad(args.ci_out)
    print(f"wrote CI subset: {args.ci_out} ({Path(args.ci_out).stat().st_size/1e6:.1f} MB) "
          f"shape={ci.shape}")

    # ---- secondary check: gating no-call counts on the CI subset ----
    from scseqfm.gating import gate_panel, PREFERRED_CLONES
    markers = sorted(set(PREFERRED_CLONES.values()))
    adt_cols = [c for c in ci.var_names.astype(str) if _norm(c) in {_norm(m) for m in markers}]
    if adt_cols:
        X = ci[:, adt_cols].X
        X = X.toarray() if hasattr(X, "toarray") else np.asarray(X)
        panel_calls = gate_panel(pd.DataFrame(X, columns=adt_cols), markers=adt_cols)
        nocall = {m: int(panel_calls[m].isna().sum()) for m in adt_cols}
        print(f"gating no-call counts on CI subset (preferred clones): {nocall}")


if __name__ == "__main__":
    main()