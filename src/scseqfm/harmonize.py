"""Gene-identifier harmonization across datasets with different references.

The spec requires mapping every dataset (Hao et al. 2021 CITE-seq PBMC,
CELLxGENE RNA, and the hg19-based GSE151511 CAR-T matrices) onto a single
gene space — Ensembl gene IDs — using *one* mapping table, keeping the shared
genes, and reporting how many were lost and whether key markers dropped out.

No realignment is performed: these are gene-level count matrices, so the only
cross-reference concern is identifier mapping (symbol/alias -> Ensembl), not
genomic coordinates. The "hg19 vs GRCh38" distinction is handled by relying on
a single authoritative symbol->Ensembl table; symbols that are stable across
both references map identically, and reference-specific aliases are resolved
through the table's alias entries.

Design:
  * ``GeneMapping``  — loads/holds a symbol/alias -> Ensembl table.
  * ``harmonize_matrix`` — reindex a (cells x genes) matrix onto Ensembl IDs.
  * ``shared_gene_space`` — intersection (or >=N datasets) across matrices.
  * ``marker_report`` — which key immunology markers survived / were lost.

All functions are deterministic and NumPy/pandas-only so they are cheap to test.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

__all__ = [
    "GeneMapping",
    "harmonize_matrix",
    "shared_gene_space",
    "marker_report",
    "KEY_MARKERS",
    "ADT_MARKERS",
]

# Canonical immunology markers used for the dropout report. Extend as the spec
# grows. These are gene *symbols*; the mapping table resolves them to Ensembl.
KEY_MARKERS: tuple[str, ...] = (
    "CD3D", "CD3E", "CD3G",        # T cells
    "CD4", "CD8A", "CD8B",         # CD4 / CD8 subsets
    "CD19", "MS4A1", "CD79A",      # B cells
    "NCAM1", "NKG7", "GNLY", "KLRD1",  # NK cells
    "CD14", "LYZ", "CSF3R",        # monocytes / myeloid
    "FCGR3A", "ITGAX",             # non-classical monocyte / DC
    "PPBP", "PF4",                 # platelets / megakaryocyte
    "HBB", "HBA1",                 # erythrocyte
    "FOXP3", "IL2RA",              # Treg
    "GNLY", "GZMB", "PRF1",        # cytotoxic
)

# Canonical ADT (protein) marker panel for the CITE-seq gating stage.
# The Hao et al. 2021 reference has up to 228 antibodies; the exact panel used
# must be confirmed against the source data and this list extended. These are
# the markers the spec names for protein-alone gating (CD4/CD8, naive/memory,
# NK, B) plus the standard lineage markers used to audit dropout.
ADT_MARKERS: tuple[str, ...] = (
    "CD3", "CD3D", "CD4", "CD8A",       # T cells / CD4 vs CD8
    "CD19", "MS4A1",                      # B cells
    "NCAM1", "CD56",                       # NK cells
    "CD14", "CD16",                         # monocytes
    "CCR7", "CD45RA", "CD45RO",         # naive vs memory (T)
    "CD62L", "CD27",                          # naive/memory (secondary)
    "FOXP3", "CD25",                          # Treg
)


@dataclass
class GeneMapping:
    """A single symbol/alias -> Ensembl-gene-ID mapping table.

    The table is a two-column CSV/TSV with header ``symbol,ensembl`` (extra
    columns are ignored). Build it once from an authoritative source (e.g. a
    GTF-derived table or ``mygene``/Ensembl BioMart export) and commit it under
    ``data/reference/`` so every dataset uses the *same* mapping — this is what
    makes the harmonization reproducible and auditable.
    """

    symbol_to_ensembl: dict[str, str] = field(default_factory=dict)
    ensembl_to_symbol: dict[str, str] = field(default_factory=dict)

    # -- constructors ---------------------------------------------------- #
    @classmethod
    def from_table(cls, path: str | Path) -> "GeneMapping":
        """Load a mapping table from a CSV/TSV file with a ``symbol,ensembl``
        header. Rows with a missing/empty Ensembl ID are skipped."""
        path = Path(path)
        delim = "\t" if path.suffix in {".tsv", ".txt"} else ","
        df = pd.read_csv(path, sep=delim, dtype=str, keep_default_na=False)
        cols = {c.lower(): c for c in df.columns}
        # accept 'ensembl' or the common abbreviation 'embl'
        ens_col = cols.get("ensembl") or cols.get("embl")
        if "symbol" not in cols or ens_col is None:
            raise ValueError(
                f"{path}: mapping table must have 'symbol' and 'ensembl' columns; "
                f"found {list(df.columns)}"
            )
        sym = cols["symbol"]
        ens = ens_col
        mapping = cls()
        for s, e in zip(df[sym], df[ens]):
            s = s.strip()
            e = e.strip()
            if not s or not e:
                continue
            # first writer wins; deterministic given a sorted/ordered table
            mapping.symbol_to_ensembl.setdefault(s.upper(), e)
            mapping.ensembl_to_symbol.setdefault(e, s)
        return mapping

    @classmethod
    def from_dict(cls, symbol_to_ensembl: dict[str, str]) -> "GeneMapping":
        m = cls()
        for s, e in symbol_to_ensembl.items():
            m.symbol_to_ensembl[s.upper()] = e
            m.ensembl_to_symbol[e] = s
        return m

    # -- lookups --------------------------------------------------------- #
    def resolve(self, symbol: str) -> str | None:
        """Resolve a gene symbol/alias to an Ensembl ID, or None if unmapped."""
        return self.symbol_to_ensembl.get(symbol.strip().upper())

    def resolve_many(self, symbols: Iterable[str]) -> dict[str, str | None]:
        return {s: self.resolve(s) for s in symbols}

    @property
    def n_symbols(self) -> int:
        return len(self.symbol_to_ensembl)


def harmonize_matrix(
    mat: np.ndarray | pd.DataFrame,
    gene_ids: Sequence[str],
    mapping: GeneMapping,
    id_type: str = "symbol",
) -> pd.DataFrame:
    """Reindex a (cells x genes) matrix onto Ensembl gene IDs.

    Parameters
    ----------
    mat : (n_cells, n_genes) array or DataFrame.
    gene_ids : the per-column identifiers as they appear in the source dataset
        (symbols, aliases, or already-Ensembl IDs depending on ``id_type``).
    mapping : the single shared :class:`GeneMapping`.
    id_type : ``"symbol"`` (resolve via mapping) or ``"ensembl"`` (pass through,
        used for datasets already keyed by Ensembl ID).

    Returns
    -------
    DataFrame indexed by cells (0..n-1) with Ensembl-ID columns. Columns that
    cannot be resolved are dropped and counted by the caller via ``marker_report``
    / the returned ``unmapped`` list. Duplicate Ensembl IDs are collapsed by
    summation (deterministic).
    """
    if isinstance(mat, np.ndarray):
        mat = pd.DataFrame(mat)
    mat = mat.copy()
    mat.columns = [str(c) for c in gene_ids]

    if id_type == "ensembl":
        col_ids = list(mat.columns)
    elif id_type == "symbol":
        col_ids = [mapping.resolve(c) or f"__UNMAPPED__{c}" for c in mat.columns]
    else:
        raise ValueError(f"unknown id_type: {id_type!r}")

    mat.columns = col_ids
    # collapse duplicate Ensembl IDs by summing counts (deterministic).
    # Use the transpose-groupby form (the non-deprecated replacement for the
    # removed ``groupby(axis=1)``); groupby sorts, which is deterministic.
    mat = mat.T.groupby(level=0).sum().T
    # drop unmapped placeholders
    keep = [c for c in mat.columns if not str(c).startswith("__UNMAPPED__")]
    unmapped = [c for c in mat.columns if str(c).startswith("__UNMAPPED__")]
    return mat[keep], unmapped  # type: ignore[return-value]


def shared_gene_space(
    matrices: Sequence[np.ndarray | pd.DataFrame],
    gene_id_lists: Sequence[Sequence[str]],
    mapping: GeneMapping,
    id_types: Sequence[str] | None = None,
    min_datasets: int | None = None,
) -> tuple[list[str], dict[str, int]]:
    """Compute the shared gene space across datasets.

    Returns ``(shared_ensembl_ids, per_dataset_counts)`` where
    ``per_dataset_counts`` maps each Ensembl ID -> number of datasets containing
    it. If ``min_datasets`` is given, only genes present in >= that many datasets
    are returned; otherwise the strict intersection is used.
    """
    if len(matrices) != len(gene_id_lists):
        raise ValueError("matrices and gene_id_lists must be aligned")
    n = len(matrices)
    if id_types is None:
        id_types = ["symbol"] * n
    elif len(id_types) != n:
        raise ValueError("id_types must align with matrices")

    per_dataset: list[set[str]] = []
    for mat, ids, id_type in zip(matrices, gene_id_lists, id_types):
        if isinstance(mat, np.ndarray):
            mat = pd.DataFrame(mat)
        cols = [str(c) for c in ids]
        if id_type == "ensembl":
            ens = set(cols)
        else:
            ens = {mapping.resolve(c) for c in cols}
            ens.discard(None)
            ens = {e for e in ens if e is not None}  # type: ignore[arg-type]
        per_dataset.append(ens)

    if min_datasets is None:
        min_datasets = len(per_dataset)
    if min_datasets < 1:
        raise ValueError("min_datasets must be >= 1")

    # count presence across datasets
    from collections import Counter

    counter: Counter[str] = Counter()
    for ens in per_dataset:
        counter.update(ens)
    shared = sorted(g for g, n in counter.items() if n >= min_datasets)
    return shared, dict(counter)


def marker_report(
    shared_ensembl: Iterable[str],
    mapping: GeneMapping,
    key_markers: Sequence[str] = KEY_MARKERS,
) -> dict[str, list[str]]:
    """Report which key immunology markers survived into the shared space.

    Returns ``{"present": [...], "absent": [...]}`` of gene *symbols*. This is
    the audit the spec asks for: "report ... whether any key markers dropped
    out."
    """
    shared = set(shared_ensembl)
    present: list[str] = []
    absent: list[str] = []
    for sym in key_markers:
        ens = mapping.resolve(sym)
        if ens is not None and ens in shared:
            present.append(sym)
        else:
            absent.append(sym)
    return {"present": present, "absent": absent}