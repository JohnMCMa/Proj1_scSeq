#!/usr/bin/env python3
"""Generate the small golden reference fixtures used by the pytest suite.

These fixtures are tiny and synthetic, committed to Git, and serve as the
regression snapshot: if a code change alters deterministic outputs, the golden
tests fail. Re-run this script *intentionally* (and commit the diff) when the
scientific spec changes the expected behavior — never as a way to "make tests
pass" after an accidental regression.

Usage:
    python scripts/make_golden.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# make the src package importable without installation
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from scseqfm.core import run_pipeline, load_counts, log1p_normalize, deterministic_embed  # noqa: E402
from scseqfm.harmonize import GeneMapping  # noqa: E402
from scseqfm.config import SEED  # noqa: E402

GOLDEN = ROOT / "tests" / "golden"


def _counts_matrix(n_cells: int = 12, n_genes: int = 8, seed: int = SEED) -> pd.DataFrame:
    """A small, deterministic synthetic counts matrix with gene symbols."""
    rng = np.random.default_rng(seed)
    genes = ["CD3D", "CD3E", "CD4", "CD8A", "CD19", "MS4A1", "NKG7", "CD14"]
    # Poisson-ish counts with a few zero cells to exercise edge cases
    counts = rng.poisson(lam=3.0, size=(n_cells, n_genes)).astype(float)
    # inject a couple of structural zeros (empty cells / dropouts)
    counts[0, :] = 0.0
    counts[3, 2] = 0.0
    df = pd.DataFrame(counts, columns=genes)
    df.index = [f"cell_{i:03d}" for i in range(n_cells)]
    return df


def main() -> None:
    GOLDEN.mkdir(parents=True, exist_ok=True)
    (GOLDEN / "expected").mkdir(parents=True, exist_ok=True)

    # 1) input counts (CSV with a header row of gene symbols)
    counts = _counts_matrix()
    counts.to_csv(GOLDEN / "input_counts.csv")

    # 2) gene mapping table (symbol -> ensembl) for harmonization tests
    mapping_rows = [
        ("CD3D", "ENSG00000167286"),
        ("CD3E", "ENSG00000198851"),
        ("CD4", "ENSG00000010610"),
        ("CD8A", "ENSG00000153563"),
        ("CD19", "ENSG00000177455"),
        ("MS4A1", "ENSG00000156738"),
        ("NKG7", "ENSG00000105374"),
        ("CD14", "ENSG00000170458"),
    ]
    with (GOLDEN / "gene_mapping.tsv").open("w") as fh:
        fh.write("symbol\tembl\n")  # 'embl' accepted as an alias for 'ensembl'
        for s, e in mapping_rows:
            fh.write(f"{s}\t{e}\n")

    # 3) run the pipeline on the golden input and snapshot the outputs
    summary = run_pipeline(GOLDEN / "input_counts.csv", GOLDEN / "expected", n_components=3)
    print("pipeline summary:", json.dumps(summary, indent=2))

    # 3b) snapshot the normalized matrix too (for tolerance-based golden tests;
    #     byte-exact float checksums are NOT cross-platform stable — LAPACK/BLAS
    #     backends differ in the last ULP — so golden comparisons use atol)
    normalized = log1p_normalize(load_counts(GOLDEN / "input_counts.csv"))
    np.save(GOLDEN / "expected" / "normalized.npy", normalized)

    # 4) donor/study label fixture for split tests
    donors = ["D1", "D1", "D2", "D2", "D3", "D3", "D4", "D4", "D5", "D5", "D6", "D6"]
    studies = ["S1"] * 6 + ["S2"] * 6
    pd.DataFrame({"donor": donors, "study": studies}).to_csv(
        GOLDEN / "split_labels.csv", index=False
    )

    # 5) metrics fixture: known labels + probabilities for cross-checking
    y_true = np.array([0, 0, 1, 1, 2, 2, 0, 1])
    # a deliberately miscalibrated but deterministic probability matrix
    y_prob = np.array([
        [0.7, 0.2, 0.1],
        [0.6, 0.3, 0.1],
        [0.1, 0.8, 0.1],
        [0.2, 0.6, 0.2],
        [0.1, 0.1, 0.8],
        [0.1, 0.2, 0.7],
        [0.5, 0.3, 0.2],
        [0.3, 0.5, 0.2],
    ])
    np.savez(GOLDEN / "metrics_fixture.npz", y_true=y_true, y_prob=y_prob)

    # 6) gating fixture: synthetic bimodal ADT channels (protein +/- structure)
    #    generated with the project seed so the fixture is reproducible.
    #    Real ADT counts are non-negative, so clip at 0 (log1p of < -1 is NaN).
    rng = np.random.default_rng(SEED)
    n_neg, n_pos = 150, 100
    # channel A: clean separation (easy gate)
    ch_a = np.maximum(0.0, np.concatenate([
        rng.normal(loc=1.0, scale=0.5, size=n_neg),
        rng.normal(loc=6.0, scale=1.0, size=n_pos),
    ]))
    # channel B: overlapping components (hard gate — tests threshold sensitivity)
    ch_b = np.maximum(0.0, np.concatenate([
        rng.normal(loc=2.0, scale=1.5, size=n_neg),
        rng.normal(loc=4.0, scale=1.5, size=n_pos),
    ]))
    # channel C: constant (degenerate — must not crash)
    ch_c = np.full(50, 3.0)
    true_pos = np.concatenate([np.zeros(n_neg, bool), np.ones(n_pos, bool)])
    np.savez(
        GOLDEN / "gating_fixture.npz",
        channel_a=ch_a,
        channel_b=ch_b,
        channel_c=ch_c,
        true_pos=true_pos,
    )

    # 7) L1 gating fixture: synthetic multi-marker panel with known truth.
    #    Build clean bimodal channels per lineage marker so the mutually
    #    exclusive L1 assignment is testable end-to-end.
    rng = np.random.default_rng(SEED)
    n_cells = 400
    # per-cell truth: each cell belongs to exactly one lineage (or none)
    lineages = ["CD4 T", "CD8 T", "NK", "B", "Mono", "DC", "other T"]
    lineage_of_cell = np.array([lineages[i % len(lineages)] for i in range(n_cells)])
    # marker channels: positive cells get high values, negatives low
    # markers needed: CD3-1, CD4-2, CD8, CD56-1, CD19, CD14, CD11c
    marker_defs = {
        "CD3-1": {"CD4 T": (6.0, 1.0), "CD8 T": (6.0, 1.0), "other T": (6.0, 1.0)},
        "CD4-2": {"CD4 T": (6.0, 1.0)},
        "CD8": {"CD8 T": (6.0, 1.0)},
        "CD56-1": {"NK": (6.0, 1.0)},
        "CD19": {"B": (6.0, 1.0)},
        "CD14": {"Mono": (6.0, 1.0)},
        "CD11c": {"DC": (6.0, 1.0)},
    }
    neg_loc, neg_scale = 1.0, 0.5
    pos_loc, pos_scale = 6.0, 1.0
    channels = {}
    for marker, pos_by_lineage in marker_defs.items():
        ch = np.full(n_cells, np.nan)
        for i, lin in enumerate(lineage_of_cell):
            if lin in pos_by_lineage:
                ch[i] = rng.normal(loc=pos_loc, scale=pos_scale)
            else:
                ch[i] = rng.normal(loc=neg_loc, scale=neg_scale)
        channels[marker] = np.maximum(0.0, ch)
    np.savez(GOLDEN / "l1_fixture.npz", **channels, lineage_of_cell=lineage_of_cell)

    print("golden fixtures written to", GOLDEN)


if __name__ == "__main__":
    main()