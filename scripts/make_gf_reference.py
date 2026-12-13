#!/usr/bin/env python3
"""Convert the official Geneformer V2 reference dictionaries to committed JSON.

The official ``geneformer`` package (NOT on PyPI; source mirrors in the HF
repo ``ctheodoris/Geneformer``) ships three pickle dictionaries next to its
``tokenizer.py``:

    token_dictionary_gc104M.pkl      gene symbol/ID -> token id (20,275)
    gene_median_dictionary_gc104M.pkl  Ensembl ID -> median expression (42,005)
    ensembl_mapping_dict_gc104M.pkl  symbol/Ensembl -> collapsed Ensembl ID (173,697)

This script converts them to JSON under ``data/reference/geneformer/`` (the
deterministic core loads JSON, never pickle — see AGENTS.md policy 4 and
``src/scseqfm/tokenize.py``), verifies an exact round-trip (converted JSON
reloads to a dict identical to the pickle), and prints SHA-256 checksums of
the ORIGINAL pickles for ``data/manifests/reference.lock.yaml``.

Usage:
    python scripts/make_gf_reference.py --dict-dir <dir with the 3 pickles>

The pickles are obtained from the official Hugging Face repo (URLs + original
checksums are recorded in data/manifests/reference.lock.yaml):
    https://huggingface.co/ctheodoris/Geneformer/tree/main/geneformer
A fourth dictionary (gene_name_id_dict_gc104M.pkl, gene name -> ID) also
ships there; it is not needed for rank-encoding tokenization (the three above
are sufficient — fidelity pinned by tests/test_tokenize.py).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "reference" / "geneformer"

PICKLES = {
    "token": "token_dictionary_gc104M.pkl",
    "median": "gene_median_dictionary_gc104M.pkl",
    "mapping": "ensembl_mapping_dict_gc104M.pkl",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def convert_one(pkl_path: Path, json_path: Path) -> None:
    with pkl_path.open("rb") as fh:
        obj = pickle.load(fh)
    if not isinstance(obj, dict):
        raise TypeError(f"{pkl_path}: expected a dict, got {type(obj)}")
    json_path.parent.mkdir(parents=True, exist_ok=True)
    # separators=(",", ":") keeps the files compact; sort_keys for stable diffs
    with json_path.open("w") as fh:
        json.dump(obj, fh, sort_keys=True, separators=(",", ":"))
    # exact round-trip verification: JSON must reload to an identical dict
    with json_path.open() as fh:
        back = json.load(fh)
    if back != obj:
        raise AssertionError(f"{pkl_path}: round-trip mismatch (float/int/str repr?)")
    print(f"OK  {pkl_path.name}: {len(obj)} entries -> {json_path.name} "
          f"({json_path.stat().st_size / 1e6:.2f} MB)  sha256(pkl)={sha256_file(pkl_path)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dict-dir", required=True, type=Path,
                    help="directory containing the three official pickles")
    args = ap.parse_args()

    for key, name in PICKLES.items():
        pkl = args.dict_dir / name
        if not pkl.exists():
            print(f"MISSING {pkl}", file=sys.stderr)
            sys.exit(1)
        convert_one(pkl, OUT / (name[:-4] + ".json"))
    print(f"\nwrote 3 JSON dictionaries to {OUT}")
    print("record the sha256(pkl) values above in data/manifests/reference.lock.yaml")


if __name__ == "__main__":
    main()
