"""Deterministic, dependency-light core of the scSeq foundation-model pipeline.

Design notes
------------
* Every function here is **pure and deterministic** given the same input. This
  is what makes a golden-data regression test meaningful: the same input must
  always produce byte-identical outputs, so any drift is a real bug.
* Heavy scientific dependencies (torch, scanpy, anndata) are intentionally NOT
  imported here. They belong in the model layer (``scseqfm.model``), which is
  imported lazily. Keeping this module NumPy-only lets the golden test and CI
  run in seconds without pulling a deep-learning stack.
* When the real scientific spec arrives, add the model-specific transforms as
  new pure functions in this module (or in ``scseqfm.model``) and extend the
  golden dataset + tests to cover them. The structure below is meant to grow,
  not to be thrown away.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import numpy as np

from .config import SEED

__all__ = [
    "load_counts",
    "log1p_normalize",
    "deterministic_embed",
    "run_pipeline",
]


# --------------------------------------------------------------------------- #
# I/O
# --------------------------------------------------------------------------- #
def load_counts(path: str | os.PathLike) -> np.ndarray:
    """Load a raw counts matrix as a float64 array of shape (n_cells, n_genes).

    Supported formats:
      * ``*.npz``  — expects a ``counts`` key.
      * ``*.csv`` / ``*.tsv`` / ``*.txt`` — delimiter-sniffed, first row =
        gene names, first column = cell barcodes (skipped as labels).

    Returns a C-contiguous float64 array. Raises ``ValueError`` on empty input.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"counts file not found: {path}")

    if path.suffix == ".npz":
        with np.load(path) as data:
            if "counts" not in data:
                raise ValueError(f"{path}: npz must contain a 'counts' array")
            mat = np.asarray(data["counts"], dtype=np.float64)
    else:
        delim = "\t" if path.suffix in {".tsv", ".txt"} else ","
        rows: list[list[float]] = []
        with path.open("r", encoding="utf-8") as fh:
            header = fh.readline()  # gene names — validated for shape only
            n_genes = len(header.rstrip("\n").split(delim))
            for line in fh:
                line = line.rstrip("\n")
                if not line:
                    continue
                vals = line.split(delim)
                # first field is the cell barcode label; drop it
                rows.append([float(v) for v in vals[1:]])
        mat = np.asarray(rows, dtype=np.float64)
        if mat.size and mat.shape[1] != n_genes - 1:
            raise ValueError(
                f"{path}: ragged matrix — expected {n_genes - 1} gene columns"
            )

    if mat.ndim != 2 or mat.size == 0:
        raise ValueError(f"{path}: expected a non-empty 2D counts matrix")
    if not np.isfinite(mat).all():
        raise ValueError(f"{path}: counts matrix contains NaN/inf")
    return np.ascontiguousarray(mat, dtype=np.float64)


# --------------------------------------------------------------------------- #
# Transforms
# --------------------------------------------------------------------------- #
def log1p_normalize(mat: np.ndarray, pseudocount: float = 1.0) -> np.ndarray:
    """Library-size (counts-per-cell) normalize then log1p.

    ``log1p(CP10k * scale + pseudocount)`` where each cell is scaled to a fixed
    total so that cell-to-cell depth differences do not dominate the embedding.
    Deterministic; no randomness involved.
    """
    mat = np.asarray(mat, dtype=np.float64)
    totals = mat.sum(axis=1, keepdims=True)
    totals[totals == 0] = 1.0  # guard empty cells
    scaled = mat / totals * 1e4  # counts per 10k
    return np.log1p(scaled + pseudocount)


def deterministic_embed(
    mat: np.ndarray, n_components: int = 2, random_state: int = SEED
) -> np.ndarray:
    """Deterministic low-dimensional embedding via truncated SVD (PCA-like).

    A real foundation model replaces this with a learned encoder; the interface
    (``(n_cells, n_genes) -> (n_cells, n_components)``) is kept stable so the
    swap is local. Sign ambiguity of SVD is removed with a fixed convention
    (make the largest-magnitude entry of each component positive) so outputs are
    reproducible across BLAS/LAPACK backends to within floating-point tolerance.
    """
    mat = np.asarray(mat, dtype=np.float64)
    n_components = min(n_components, min(mat.shape))
    # center columns (gene-mean centering), the PCA convention
    centered = mat - mat.mean(axis=0, keepdims=True)
    # economy SVD; lapack is deterministic for a fixed input on a given machine
    u, _s, _vt = np.linalg.svd(centered, full_matrices=False)
    embed = u[:, :n_components] * _s[:n_components]
    # sign convention: largest |value| per component made positive
    for j in range(embed.shape[1]):
        col = embed[:, j]
        idx = int(np.argmax(np.abs(col)))
        if col[idx] < 0:
            embed[:, j] *= -1.0
    return np.ascontiguousarray(embed, dtype=np.float64)


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def run_pipeline(
    counts_path: str | os.PathLike,
    out_dir: str | os.PathLike,
    n_components: int = 2,
) -> dict:
    """Run the full transform pipeline and write artifacts to ``out_dir``.

    Writes:
      * ``embedding.npy``  — (n_cells, n_components) float64
      * ``embedding.tsv``  — same values, tab-separated, human-readable
      * ``summary.json``   — shapes + checksums for regression checking

    Returns the ``summary`` dict. Deterministic given the same input.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    counts = load_counts(counts_path)
    normalized = log1p_normalize(counts)
    embed = deterministic_embed(normalized, n_components=n_components)

    np.save(out_dir / "embedding.npy", embed)
    _write_tsv(out_dir / "embedding.tsv", embed)

    summary = {
        "n_cells": int(embed.shape[0]),
        "n_components": int(embed.shape[1]),
        "embedding_checksum": _checksum(embed),
        "normalized_checksum": _checksum(normalized),
    }
    _write_summary(out_dir / "summary.json", summary)
    return summary


# --------------------------------------------------------------------------- #
# small helpers (kept private)
# --------------------------------------------------------------------------- #
def _checksum(arr: np.ndarray) -> str:
    import hashlib

    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()[:16]


def _write_tsv(path: Path, arr: np.ndarray) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for row in arr:
            fh.write("\t".join(f"{v:.12g}" for v in row) + "\n")


def _write_summary(path: Path, summary: dict) -> None:
    import json

    with path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, sort_keys=True)
        fh.write("\n")