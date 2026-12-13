#!/usr/bin/env python3
"""Generate the Geneformer tokenization fidelity golden fixtures.

The fixtures pin the behavior of ``scseqfm.tokenize`` (our deterministic port
of the official Geneformer rank-encoding tokenizer) against the OFFICIAL
implementation's output. Two artifacts are written to ``tests/golden/``:

    geneformer_tokenization_input.npz     synthetic counts + gene IDs + n_counts
    geneformer_tokenization_expected.npz  official tokenized output (flat seqs,
                                          offsets, kept indices, kept gene IDs)

The synthetic input is deterministic (seed 20200208) and exercises every branch
of the official tokenization path that matters for this project:
  * 37 distinct real ENSG IDs from the V2 token dictionary (identity mapping),
  * 1 duplicated ENSG column (exercises the official duplicate-collapse/sum),
  * 2 unmapped fake IDs (excluded by the genelist filter),
  * 1 empty cell (excluded by the official with a warning),
  * Poisson counts with structural zeros (dropout / tie edge cases).

Regeneration requires the official ``tokenizer.py`` source (the package is not
on PyPI; its source mirrors from the HF repo ``ctheodoris/Geneformer``).
Download it once and record its checksum in
``data/manifests/reference.lock.yaml``:

    curl -L -o geneformer_tokenizer_official.py \
        https://huggingface.co/ctheodoris/Geneformer/resolve/main/geneformer/tokenizer.py

then run (any environment with numpy+pandas+scanpy+anndata works; the scratch
venv used for the 2026-12-11 verification is fine):

    python scripts/make_gf_golden.py --official-tokenizer <path>

The script imports the official module directly (bypassing the package
``__init__``), runs BOTH the official tokenizer and our port on the same
input, asserts exact agreement, and commits the official output as the fixture.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import types
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from scseqfm.config import SEED  # noqa: E402
from scseqfm import tokenize as tf  # noqa: E402

GOLDEN = ROOT / "tests" / "golden"
DICT_DIR = ROOT / "data" / "reference" / "geneformer"


def _load_official(tokenizer_path: Path) -> types.ModuleType:
    """Import the official geneformer.tokenizer module by file path.

    The official package ``__init__`` eagerly loads pickle dictionaries and the
    package is not installable from PyPI; we exec the official source directly
    inside a shim ``geneformer`` package (its tokenizer.py does relative
    imports: ``from . import ...``). ``__file__`` is set so the module-level
    path constants resolve, and the REAL pickle dictionary paths are passed to
    the constructor.

    One documented source transformation is applied (see WRITUP.md): the
    official h5ad path uses pandas-1.x positional bracket indexing
    ``series[np_int_array]`` (lines 544/547 of tokenizer.py), which raises
    ``KeyError`` on pandas >= 2 (label-based). We rewrite those two
    occurrences to ``.iloc[...]`` — the exact positional semantics the
    official code intends — and assert the replacement count. Everything else
    runs unmodified.
    """
    pkg = types.ModuleType("geneformer")
    pkg.__path__ = []
    pkg.__dict__["__file__"] = str(tokenizer_path)
    # The official __init__.py exposes these constants; provide inert values
    # (the constructor takes explicit paths, so defaults are never used).
    pkg.ENSEMBL_MAPPING_FILE = ""
    pkg.GENE_MEDIAN_FILE = ""
    pkg.TOKEN_DICTIONARY_FILE = ""
    sys.modules["geneformer"] = pkg

    src = tokenizer_path.read_text()
    # pandas>=2 positional-indexing fix (2 occurrences, h5ad path only; the
    # loompy path at 648/651 uses a different expression and is untouched).
    bad = 'adata.var["ensembl_id_collapsed"][coding_miRNA_loc]'
    good = 'adata.var["ensembl_id_collapsed"].iloc[coding_miRNA_loc]'
    n = src.count(bad)
    assert n == 2, f"expected 2 positional-indexing occurrences, found {n}"
    src = src.replace(bad, good)

    mod = types.ModuleType("geneformer.tokenizer")
    mod.__dict__["__file__"] = str(tokenizer_path)
    mod.__dict__["__name__"] = "geneformer.tokenizer"
    mod.__dict__["__package__"] = "geneformer"
    exec(compile(src, str(tokenizer_path), "exec"), mod.__dict__)
    sys.modules["geneformer.tokenizer"] = mod
    return mod


def _build_input_h5ad(path: Path) -> tuple[np.ndarray, list[str], np.ndarray]:
    """Deterministic synthetic input: 24 cells x 40 columns (see docstring)."""
    import anndata as ad

    dicts = tf.load_gene_dicts()
    token_dict = dicts["token"]
    # 37 distinct real ENSG keys, deterministic selection from sorted keys
    ensk_keys = sorted(k for k in token_dict if k.startswith("ENSG"))
    rng = np.random.default_rng(SEED)
    pick = rng.choice(len(ensk_keys), size=37, replace=False)
    real_ids = [ensk_keys[i] for i in sorted(pick)]
    # gene columns: 37 distinct real + 1 duplicate of the first + 2 unmapped fakes
    gene_ids = real_ids + [real_ids[0], "ENSG99999999991", "ENSG99999999992"]
    assert len(gene_ids) == 40

    n_cells = 24
    counts = rng.poisson(lam=5.0, size=(n_cells, 40)).astype(np.float64)
    counts[0, :] = 0.0  # empty cell: all-zero counts + positive n_counts
    n_counts = counts.sum(axis=1)
    n_counts[0] = 42.0  # positive so 0/n_counts -> exact zeros -> official
    # excludes the cell via its `cell.size == 0` check. (If n_counts were 0,
    # 0/0 -> NaN, and NaN != 0 makes np.nonzero select everything — the
    # official would emit a full-length all-NaN-ranked sequence instead of
    # excluding it. We pin the exclusion path, not the NaN path.)
    counts[5, 3] = 0.0  # structural zeros
    counts[7, 10] = 0.0

    obs_names = [f"cell_{i:03d}" for i in range(n_cells)]
    adata = ad.AnnData(X=counts)
    adata.obs_names = obs_names
    adata.var_names = gene_ids
    adata.var["ensembl_id"] = gene_ids
    adata.obs["n_counts"] = n_counts
    # dummy column: the official h5ad path requires custom_attr_name_dict
    # columns to exist in obs (workaround for the upstream empty-cell bug)
    adata.obs["dummy_attr"] = 1
    adata.write_h5ad(path)
    return counts, gene_ids, n_counts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--official-tokenizer", required=True, type=Path,
                    help="path to the official geneformer/tokenizer.py source")
    ap.add_argument("--dict-dir", default=ROOT / "data" / "raw" / "geneformer",
                    type=Path,
                    help="directory with the three official pickle dictionaries "
                         "(default: data/raw/geneformer/, gitignored)")
    args = ap.parse_args()

    GOLDEN.mkdir(parents=True, exist_ok=True)
    tmp = GOLDEN / "_gf_gen_tmp.h5ad"
    counts, gene_ids, n_counts = _build_input_h5ad(tmp)

    # --- official path ---
    official = _load_official(args.official_tokenizer)
    # NOTE: custom_attr_name_dict is required here only to work around an
    # upstream bug — the official h5ad path crashes with AttributeError
    # ('NoneType' has no 'items') when empty cells are present and
    # custom_attr_name_dict is None (tokenizer.py:611). See WRITUP.md.
    tok = official.TranscriptomeTokenizer(
        token_dictionary_file=str(args.dict_dir / "token_dictionary_gc104M.pkl"),
        gene_median_file=str(args.dict_dir / "gene_median_dictionary_gc104M.pkl"),
        gene_mapping_file=str(args.dict_dir / "ensembl_mapping_dict_gc104M.pkl"),
        model_input_size=4096,
        special_token=True,
        collapse_gene_ids=True,
        use_h5ad_index=False,
        custom_attr_name_dict={"dummy_attr": "dummy_attr"},
    )
    tokenized_cells, _metadata, _counts = tok.tokenize_anndata(
        str(tmp), target_sum=10_000, file_format="h5ad"
    )
    official_seqs = [np.asarray(s, dtype=np.int64) for s in tokenized_cells]

    # --- our port ---
    dicts = tf.load_gene_dicts()
    my_seqs, my_kept = tf.tokenize_matrix(
        counts, gene_ids, n_counts,
        token_dict=dicts["token"], gene_median=dicts["median"],
        mapping_dict=dicts["mapping"], target_sum=10_000.0,
    )

    # --- exact agreement check ---
    assert len(my_seqs) == len(official_seqs), (
        f"cell count mismatch: mine {len(my_seqs)} vs official {len(official_seqs)}")
    for i, (m, o) in enumerate(zip(my_seqs, official_seqs)):
        assert np.array_equal(m, o), f"cell {i}: token mismatch"
    print(f"FIDELITY OK: {len(my_seqs)} cells, all token sequences exactly equal "
          "to the official implementation's output")

    # --- record what the official kept (for the fixture + tests) ---
    # kept genes: recompute the official's post-filter gene set deterministically
    # (mapping -> collapse -> genelist filter); order = first appearance
    mapping = dicts["mapping"]
    token_dict = dicts["token"]
    collapsed = [mapping.get(str(g).upper()) for g in gene_ids]
    seen, kept_genes = set(), []
    for cid in collapsed:
        if cid is not None and cid in token_dict and cid not in seen:
            seen.add(cid)
            kept_genes.append(cid)
    print(f"kept genes after official filter: {len(kept_genes)} "
          f"(input {len(gene_ids)}; dropped: unmapped + out-of-vocab)")

    # --- save fixtures ---
    input_path = GOLDEN / "geneformer_tokenization_input.npz"
    np.savez(input_path,
             counts=counts,
             gene_ids=np.array(gene_ids, dtype=str),
             n_counts=n_counts)

    flat = np.concatenate([s if s.size else np.empty(0, np.int64) for s in official_seqs])
    offsets = np.zeros(len(official_seqs) + 1, dtype=np.int64)
    for i, s in enumerate(official_seqs):
        offsets[i + 1] = offsets[i] + s.size
    # kept cell indices: the official excludes empty cells; our kept array matches
    expected_path = GOLDEN / "geneformer_tokenization_expected.npz"
    np.savez(expected_path,
             seq_flat=flat,
             seq_offsets=offsets,
             kept_idx=np.asarray(my_kept, dtype=np.int64),
             kept_gene_ids=np.array(kept_genes, dtype=str))

    tmp.unlink(missing_ok=True)
    print(f"wrote {input_path.name} + {expected_path.name} to {GOLDEN}")


if __name__ == "__main__":
    main()
