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

Cross-corpus fixtures (``--build cross`` or ``--build all``), from the
curated Eryilmaz 2026 / Fachrul Indonesia h5ads:
   * ``tests/golden/cellxgene_eryilmaz_subset_ci.h5ad``   — COMMITTED. ~2,000
     cells, ALL genes (corpus-full space); obs = donor_id + project-L1
     (via the curated label map) + the author's source class.
   * ``tests/golden/cellxgene_indonesia_subset_ci.h5ad``  — COMMITTED. Same.
   * ``tests/golden/cellxgene_{eryilmaz,indonesia}_selection.csv`` —
     COMMITTED selection records.
These are the eval targets for the transfer plan's rows R11/R12 (cross-corpus
fine-tune). The files are read backed; only the selected rows are written.

Usage:
    python scripts/make_golden_subset.py                # hao only (historical)
    python scripts/make_golden_subset.py --build cross  # the two cross-corpus fixtures
    python scripts/make_golden_subset.py --build all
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


def select_cells(
    adata,
    label_col: str = "celltype.l1",
    donor_col: str = "donor_id",
    seed: int = SEED,
    total_cells: int = TOTAL_CELLS,
    rare_fraction: float = RARE_FRACTION,
    rare_floor: int = RARE_FLOOR,
) -> pd.DataFrame:
    """Return a DataFrame of selected barcodes with stratum columns.

    Policy (applies to the Hao subset and the cross-corpus fixtures alike):
    classes below ``rare_fraction`` of the source get ``rare_floor`` cells
    (capped at their available size); common classes split the remaining
    budget proportionally to their source share. One seeded permutation per
    class — deterministic for a fixed seed.
    """
    obs = adata.obs
    l1 = obs[label_col].astype(str)
    donor = obs[donor_col].astype(str)
    barcodes = obs.index.astype(str)

    counts = l1.value_counts()
    total = int(counts.sum())
    rare_classes = [c for c in counts.index if counts[c] / total < rare_fraction]

    rng = np.random.default_rng(seed)
    selected: list[str] = []

    # rare classes: floor per class, spread across donors proportionally
    for cls in sorted(rare_classes):
        cls_bc = barcodes[l1 == cls].to_numpy()
        n = min(rare_floor, len(cls_bc))
        if n < len(cls_bc):
            idx = rng.permutation(len(cls_bc))[:n]
        else:
            idx = np.arange(len(cls_bc))
        selected.extend(cls_bc[idx].tolist())

    # common classes: proportional to source share of the remaining budget
    remaining = total_cells - len(selected)
    common = [c for c in counts.index if c not in rare_classes]
    common_total = int(sum(counts[c] for c in common))
    for cls in sorted(common):
        n = int(round(remaining * counts[cls] / common_total))
        cls_bc = barcodes[l1 == cls].to_numpy()
        n = min(n, len(cls_bc))
        idx = rng.permutation(len(cls_bc))[:n]
        selected.extend(cls_bc[idx].tolist())

    # The record schema is fixed (barcode, donor_id, celltype_l1, stratum) so
    # the committed Hao selection CSV keeps its historical column names.
    sel = pd.DataFrame({"barcode": selected})
    sel["donor_id"] = donor.reindex(sel["barcode"]).astype(str).values
    sel["celltype_l1"] = l1.reindex(sel["barcode"]).astype(str).values
    sel["stratum"] = sel["donor_id"] + "|" + sel["celltype_l1"]
    return sel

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


# obs/var columns kept in the cross-corpus CI fixtures. var is whitelisted (the
# Indonesia file carries ~200 author VST-normalisation provenance columns that
# would bloat the committed fixture); obs is reduced to what the transfer eval
# needs (donor splits + the project-L1 labels + the author's source class for
# provenance reporting).
CROSS_OBS_KEEP = ("donor_id", "celltype.l1", "source_cell_type")
CROSS_VAR_KEEP = ("feature_name", "feature_reference", "feature_biotype", "feature_type")

CROSS_CORPORA = {
    "cellxgene_eryilmaz_vaccine_pbmc": {
        "default_path": "data/curated/cellxgene_eryilmaz_vaccine_pbmc.h5ad",
        "ci_out": "tests/golden/cellxgene_eryilmaz_subset_ci.h5ad",
        "selection_out": "tests/golden/cellxgene_eryilmaz_selection.csv",
    },
    "cellxgene_indonesia_pbmc": {
        "default_path": "data/curated/cellxgene_indonesia_pbmc.h5ad",
        "ci_out": "tests/golden/cellxgene_indonesia_subset_ci.h5ad",
        "selection_out": "tests/golden/cellxgene_indonesia_selection.csv",
    },
}


def build_hao(args):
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


def build_cross_corpus(corpus_path: str, dataset: str, ci_out: str, selection_out: str):
    """Build one cross-corpus golden fixture (committed, ~2,000 cells, all genes).

    The labels are the curated map's project-L1 targets (100% coverage
    enforced); the gene space is the corpus's FULL gene set — these fixtures
    are the eval targets for plan rows R11/R12, whose references are
    corpus-full (G3) pretrains. The file is read backed so the full matrix
    never sits in RAM; only the selected rows are materialised.
    """
    import anndata as ad

    from scseqfm.label_maps import composition, label_map_for_dataset, map_labels

    lm = label_map_for_dataset(dataset)
    adata = ad.read_h5ad(corpus_path, backed="r")
    print(f"loaded {dataset} (backed): {adata.shape}")

    src = np.asarray(adata.obs[lm.source_column])
    l1 = map_labels(src, lm)  # raises on any unmapped value (100% coverage)
    adata.obs["celltype.l1"] = l1
    adata.obs["source_cell_type"] = src

    vc = pd.Series(l1).value_counts()
    total = len(l1)
    print("project-L1 composition (mapped):")
    for cls, n in vc.items():
        rare = "RARE" if n / total < RARE_FRACTION else "    "
        print(f"  {cls:8s} {n:>8d} ({100 * n / total:5.1f}%) {rare}")
    print("source-class breakdown per L1 target:")
    for tgt, parts in composition(src, lm).items():
        print(f"  {tgt:8s} <- " + ", ".join(f"{s}({n})" for s, n in parts.items()))

    sel = select_cells(adata, label_col="celltype.l1", donor_col="donor_id")
    sel["source_cell_type"] = (
        pd.Series(src, index=adata.obs.index).reindex(sel["barcode"]).astype(str).values
    )
    print(f"selected {len(sel)} cells across {sel['stratum'].nunique()} strata "
          f"({sel['donor_id'].nunique()} donors, {sel['celltype_l1'].nunique()} l1 classes)")

    Path(selection_out).parent.mkdir(parents=True, exist_ok=True)
    sel.to_csv(selection_out, index=False)
    print(f"wrote selection record: {selection_out} ({Path(selection_out).stat().st_size} bytes)")

    sub = adata[sel["barcode"].tolist()].to_memory()  # materialise only the selected rows
    adata.file.close()
    del adata

    # raw-counts sanity check (cheap: touches only the sparse data blocks)
    X = sub.X
    if hasattr(X, "data"):
        ok = bool(np.all(X.data == np.round(X.data)) and np.all(X.data >= 0))
    else:
        ok = bool(np.all(X == np.round(X)) and np.all(X >= 0))
    print(f"X is non-negative integer counts: {ok}")
    if not ok:
        raise SystemExit(
            f"{dataset}: fixture X is not raw integer counts — check the curated "
            "file (the model consumes counts, not normalised values)"
        )

    # slim: keep only the eval-relevant obs/var columns
    sub.obs = sub.obs[list(CROSS_OBS_KEEP)]
    keep_var = [c for c in CROSS_VAR_KEEP if c in sub.var.columns]
    sub.var = sub.var[keep_var]
    sub.obsm = {}
    sub.obsp = {}
    sub.uns = {}

    Path(ci_out).parent.mkdir(parents=True, exist_ok=True)
    sub.write_h5ad(ci_out, compression="gzip")
    size = Path(ci_out).stat().st_size / 1e6
    print(f"wrote CI fixture: {ci_out} ({size:.1f} MB) shape={sub.shape}")
    del sub


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "--build",
        choices=["hao", "cross", "all"],
        default="hao",
        help="which fixtures to build (default: hao = the historical behaviour)",
    )
    ap.add_argument("--merged", default=str(ROOT / "data/curated/hao2021_pbmc_multimodal.h5ad"))
    ap.add_argument("--ci-out", default=str(ROOT / "tests/golden/hao_subset_ci.h5ad"))
    ap.add_argument("--full-out", default=str(ROOT / "data/curated/hao_subset_full.h5ad"))
    ap.add_argument("--selection-out", default=str(ROOT / "tests/golden/hao_subset_selection.csv"))
    legacy_alias = {"cellxgene_eryilmaz_vaccine_pbmc": "--eryilmaz",
                    "cellxgene_indonesia_pbmc": "--indonesia"}
    for key, spec in CROSS_CORPORA.items():
        ap.add_argument(f"--{key}", legacy_alias[key],
                        default=str(ROOT / spec["default_path"]),
                        help=f"curated h5ad for {key} (alias: {legacy_alias[key]})")
    ap.add_argument("--eryilmaz-out", default=str(ROOT / CROSS_CORPORA["cellxgene_eryilmaz_vaccine_pbmc"]["ci_out"]))
    ap.add_argument("--indonesia-out", default=str(ROOT / CROSS_CORPORA["cellxgene_indonesia_pbmc"]["ci_out"]))
    ap.add_argument("--eryilmaz-selection", default=str(ROOT / CROSS_CORPORA["cellxgene_eryilmaz_vaccine_pbmc"]["selection_out"]))
    ap.add_argument("--indonesia-selection", default=str(ROOT / CROSS_CORPORA["cellxgene_indonesia_pbmc"]["selection_out"]))
    args = ap.parse_args()

    if args.build in ("hao", "all"):
        build_hao(args)
    if args.build in ("cross", "all"):
        build_cross_corpus(args.cellxgene_eryilmaz_vaccine_pbmc, "cellxgene_eryilmaz_vaccine_pbmc",
                           args.eryilmaz_out, args.eryilmaz_selection)
        build_cross_corpus(args.cellxgene_indonesia_pbmc, "cellxgene_indonesia_pbmc",
                           args.indonesia_out, args.indonesia_selection)


if __name__ == "__main__":
    main()