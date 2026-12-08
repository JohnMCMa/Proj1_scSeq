#!/usr/bin/env python3
"""Verify whether an h5ad is whole-cell or nuclei suspension.

Resolves the CELLxGENE `suspension_type` metadata discrepancy for the
Eryilmaz et al. 2026 (JCI Insight, doi:10.1172/jci.insight.199245) PBMC
collection: the CELLxGENE API reports `suspension_type: nucleus`, but the
paper describes whole-cell PBMC ("isolated PBMCs", surface-protein measured
by DOGMA-Seq, Cell Hashing multiplexing). Isolated nuclei lack a plasma
membrane, so surface epitopes cannot be antibody-stained; whole cells retain
cytoplasmic mitochondria and their transcripts. Two empirical signals settle it:

  1. **Mitochondrial-gene fraction.** Whole cells carry cytoplasmic mtDNA
     transcripts (MT-RNR1/2, MT-ND*, MT-CO*, ...), typically 5-30% of counts
     in PBMC. Nuclei are depleted of cytoplasmic mitochondria (<1-2%).
  2. **Surface-protein (ADT) channels.** Surface epitopes require an intact
     plasma membrane; their presence implies whole cells.

MT gene identification handles both gene keyings: Ensembl-keyed var (matched
against an embedded authoritative list from Ensembl REST) or symbol-keyed var
(MT-* prefix).

Usage:
    python scripts/verify_suspension.py <path-or-url>
    python scripts/verify_suspension.py data/raw/all_pbmc.h5ad
    python scripts/verify_suspension.py https://datasets.cellxgene.cziscience.com/d71de9ae-523a-452b-9578-d006da7fb487.h5ad --json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.request
from pathlib import Path

import numpy as np

# Authoritative human mitochondrial gene -> Ensembl ID (Ensembl REST lookup,
# GRCh38/Ensembl 114; these IDs are stable across releases). 13 protein-coding
# + 2 rRNA genes; the 22 tRNAs (MT-T*) are usually not captured in 3' poly-A
# data and are not needed for the fraction check.
MT_ENSEMBL: dict[str, str] = {
    "MT-ND1": "ENSG00000198888",
    "MT-ND2": "ENSG00000198763",
    "MT-ND3": "ENSG00000198840",
    "MT-ND4": "ENSG00000198886",
    "MT-ND4L": "ENSG00000212907",
    "MT-ND5": "ENSG00000198786",
    "MT-ND6": "ENSG00000198695",
    "MT-CO1": "ENSG00000198804",
    "MT-CO2": "ENSG00000198712",
    "MT-CO3": "ENSG00000198938",
    "MT-ATP6": "ENSG00000198899",
    "MT-ATP8": "ENSG00000228253",
    "MT-CYB": "ENSG00000198727",
    "MT-RNR1": "ENSG00000211459",
    "MT-RNR2": "ENSG00000210082",
}
# Non-polyadenylated mt-rRNA genes. In standard 10x 3' poly-A whole-cell data
# these are usually among the top-expressed genes; their absence indicates a
# cap-selected / 5'-like chemistry (e.g. DOGMA-Seq), which makes the MT
# fraction non-comparable to 3' references.
MT_RRNA = ("MT-RNR1", "MT-RNR2")
MT_ENSEMBL_SET = set(MT_ENSEMBL.values())
MT_SYMBOL_RE = re.compile(r"^MT-", re.IGNORECASE)
# Surface-protein / ADT channel naming patterns (BioLegend-style panel names)
ADT_RE = re.compile(r"^(CD\d|Rat-IgG|Rag-IgG|Ig[DM]\b|TCR-)", re.IGNORECASE)
# var columns whose values can flag antibody/ADT features. Matched by EXACT
# value (lowercased), never by substring — substring "protein" matches
# "protein_coding", the biotype of essentially every gene, which false-positived
# ~19k genes as "ADT channels" on the Eryilmaz 2026 file.
ADT_BIOTYPE_COLUMNS = ("feature_biotype", "feature_type", "biotype")
ADT_BIOTYPES = frozenset(
    {"antibody", "adt", "antibody_capture", "antibody capture", "cite_seq", "citeseq"}
)

# Verdict thresholds on the per-cell mitochondrial fraction (median across cells)
MT_WHOLE_CELL = 0.03   # >= 3%  -> whole-cell signal
MT_NUCLEI = 0.01       # <  1%  -> nuclei signal


def _open(path: str, backed: bool = True):
    import anndata

    return anndata.read_h5ad(path, backed="r" if backed else None)


def _url_filename(src: str) -> str:
    """Last path segment of a URL, or a fallback name."""
    clean = src.split("?")[0].split("#")[0].rstrip("/")
    name = clean.rsplit("/", 1)[-1]
    return name or "download.h5ad"


def _resolve_source(src: str, raw_dir: Path) -> Path:
    """Return a local path; download if `src` is a URL."""
    if re.match(r"^https?://", src):
        raw_dir.mkdir(parents=True, exist_ok=True)
        dest = raw_dir / _url_filename(src)
        if not dest.exists():
            print(f"Downloading {src} -> {dest} ...", file=sys.stderr)
            urllib.request.urlretrieve(src, dest)
        return dest
    p = Path(src)
    if not p.exists():
        raise FileNotFoundError(p)
    return p


def identify_mt_genes(adata) -> tuple[np.ndarray, list[str], str]:
    """Return (column positions of MT genes, symbols, strategy used)."""
    var_index = np.asarray(adata.var_names.astype(str))
    # Case 1: var index is Ensembl-keyed
    if var_index.size and re.match(r"^ENSG\d+", str(var_index[0])):
        idx = np.array([i for i, g in enumerate(var_index) if g in MT_ENSEMBL_SET])
        syms = [s for s, e in MT_ENSEMBL.items() if e in set(var_index[idx])]
        if idx.size:
            return idx, sorted(syms), "ensembl-index"
    # Case 2: var index (or a symbol column) is symbol-keyed
    for names in (var_index,):
        idx = np.array([i for i, g in enumerate(names) if MT_SYMBOL_RE.match(g)])
        if idx.size:
            return idx, sorted(names[idx].tolist()), "symbol-index"
    # Case 3: a var column holds symbols (e.g. feature_name / gene_symbol)
    for col in adata.var.columns:
        vals = adata.var[col].astype(str)
        if vals.str.match(r"^MT-").any():
            idx = np.array([i for i, g in enumerate(vals) if MT_SYMBOL_RE.match(g)])
            return idx, sorted(vals[idx].tolist()), f"symbol-column:{col}"
    return np.array([], dtype=int), [], "none"


def find_adt_channels(adata) -> list[str]:
    """Surface-protein / antibody-capture channels, by name or feature type.

    Biotype columns are matched by EXACT value against ``ADT_BIOTYPES`` — never
    by substring. Substring matching on "protein" catches "protein_coding" (the
    biotype of nearly every gene) and false-positives thousands of genes.
    """
    found: list[str] = []
    names = np.asarray(adata.var_names.astype(str))
    found += [str(g) for g in names if ADT_RE.match(g)]
    for col in adata.var.columns:
        if col.lower() in ADT_BIOTYPE_COLUMNS:
            vals = adata.var[col].astype(str).str.strip().str.lower()
            mask = vals.isin(ADT_BIOTYPES)
            found += [str(g) for g in names[mask]]
    # de-dup, preserve order
    seen, out = set(), []
    for f in found:
        if f not in seen:
            seen.add(f)
            out.append(f)
    return out


def mt_fraction_per_cell(adata, mt_idx: np.ndarray) -> np.ndarray:
    """Per-cell fraction of counts coming from MT genes.

    Reads X in row chunks so it works for dense, sparse, HDF5-backed, and
    in-memory matrices without loading the whole file into RAM. (In backed
    mode ``adata.X`` is an h5py Dataset, which has no ``.sum``.)
    """
    n = adata.n_obs
    if mt_idx.size == 0:
        return np.full(n, np.nan)
    total = np.zeros(n, dtype=np.float64)
    mt = np.zeros(n, dtype=np.float64)
    X = adata.X
    chunk = 4096
    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        block = X[start:stop]
        if hasattr(block, "toarray"):  # sparse
            block = block.toarray()
        block = np.asarray(block, dtype=np.float64)
        total[start:stop] = block.sum(axis=1)
        mt[start:stop] = block[:, mt_idx].sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        frac = np.where(total > 0, mt / total, 0.0)
    return frac


def verdict(mt_med: float, n_adt: int) -> tuple[str, str]:
    """Return (verdict, reasoning)."""
    if n_adt > 0:
        return (
            "whole-cell",
            f"{n_adt} surface-protein/ADT channel(s) present — nuclei lack a "
            "plasma membrane and cannot be epitope-stained",
        )
    if np.isnan(mt_med):
        return "unknown", "no MT genes identified in var; inspect manually"
    if mt_med >= MT_WHOLE_CELL:
        return "whole-cell", f"MT fraction median {mt_med:.1%} (cytoplasmic mito transcripts present)"
    if mt_med < MT_NUCLEI:
        return "nuclei", f"MT fraction median {mt_med:.2%} (cytoplasmic mito transcripts depleted)"
    return "ambiguous", f"MT fraction median {mt_med:.1%} is intermediate; inspect manually"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("source", help="path to .h5ad, or http(s) URL (downloaded to data/raw/)")
    ap.add_argument("--raw-dir", default="data/raw", help="download directory for URLs")
    ap.add_argument("--in-memory", action="store_true", help="load fully instead of backed mode")
    ap.add_argument("--json", action="store_true", help="machine-readable output")
    args = ap.parse_args(argv)

    path = _resolve_source(args.source, Path(args.raw_dir))
    adata = _open(path, backed=not args.in_memory)

    mt_idx, mt_syms, strategy = identify_mt_genes(adata)
    frac = mt_fraction_per_cell(adata, mt_idx)
    mt_med = float(np.nanmedian(frac)) if frac.size and not np.all(np.isnan(frac)) else float("nan")
    adt = find_adt_channels(adata)
    v, reason = verdict(mt_med, len(adt))

    # mt-rRNA presence: absence indicates non-poly-A-selected chemistry, which
    # makes the MT fraction non-comparable to standard 3' whole-cell references
    mt_rrna_present = sorted(set(MT_RRNA) & set(mt_syms))
    mt_rrna_absent = sorted(set(MT_RRNA) - set(mt_syms))

    report = {
        "file": str(path),
        "n_obs": int(adata.n_obs),
        "n_var": int(adata.n_vars),
        "var_keying_strategy": strategy,
        "mt_genes_found": len(mt_syms),
        "mt_genes": mt_syms,
        "mt_rrna_present": mt_rrna_present,
        "mt_rrna_absent": mt_rrna_absent,
        "mt_fraction_median": mt_med,
        "mt_fraction_mean": float(np.nanmean(frac)) if frac.size else None,
        "mt_fraction_p25_p75": [
            float(np.nanpercentile(frac, 25)),
            float(np.nanpercentile(frac, 75)),
        ] if frac.size else None,
        "adt_channels_found": len(adt),
        "adt_examples": adt[:10],
        "verdict": v,
        "reasoning": reason,
        "note": "CELLxGENE API reports suspension_type=nucleus for this collection; "
                "the paper (doi:10.1172/jci.insight.199245) describes whole-cell PBMC. "
                "This script settles it empirically.",
    }
    if mt_rrna_absent:
        report["note"] += (
            f" NOTE: mt-rRNA genes {mt_rrna_absent} absent from var — chemistry is "
            "not standard 3' poly-A selection; MT fraction is not comparable to 3' "
            "whole-cell references (mt-rRNA usually dominates them)."
        )

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"File:            {report['file']}")
        print(f"Shape:           {report['n_obs']:,} cells x {report['n_var']:,} genes")
        print(f"Var keying:      {strategy} ({len(mt_syms)} MT genes found)")
        print(f"MT fraction:     median {mt_med:.4f}" if not np.isnan(mt_med) else "MT fraction:     n/a")
        if report["mt_fraction_p25_p75"]:
            p25, p75 = report["mt_fraction_p25_p75"]
            print(f"                 IQR [{p25:.4f}, {p75:.4f}]")
        if mt_rrna_absent:
            print(f"mt-rRNA:         ABSENT {mt_rrna_absent} — chemistry is not standard "
                  "3' poly-A; MT fraction not comparable to 3' references")
        print(f"ADT channels:    {len(adt)}" + (f" (e.g. {', '.join(adt[:5])})" if adt else ""))
        print(f"VERDICT:         {v}")
        print(f"Reasoning:       {reason}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())