#!/usr/bin/env python3
"""Generate the scGPT task-space symbol map (ENSG -> symbol) golden fixture.

The scGPT vocabulary (``vocab.json``, 60,697 entries) is keyed by gene
**symbol**, while the project's harmonized data (and the golden CI fixture
``tests/golden/hao_subset_ci.h5ad``) is Ensembl-keyed. This script resolves
the fixture's 191 RNA genes (ENSG) to their official symbols via MyGene.info
(``scopes='ensembl.gene'``) and writes the committed mapping fixture
``tests/golden/scgpt_task_space_symbols.json`` (``{ensg: symbol}``, sorted).

Why a committed fixture and not a runtime query: evaluation must be
reproducible from locked inputs + committed code only (AGENTS.md policy 3) —
no network at eval time. MyGene.info symbols are an external snapshot; if the
scGPT vocabulary or the fixture's gene set changes, regenerate and commit the
diff with an explanatory message (golden-fixture policy, AGENTS.md policy 2).

Usage:
    ./.venv-scgpt/bin/python scripts/make_scgpt_symbol_map.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import anndata as ad

ROOT = Path(__file__).resolve().parent.parent
H5AD_GOLDEN = ROOT / "tests" / "golden" / "hao_subset_ci.h5ad"
OUT = ROOT / "tests" / "golden" / "scgpt_task_space_symbols.json"


def main() -> int:
    if not H5AD_GOLDEN.exists():
        print(f"MISSING input fixture: {H5AD_GOLDEN}", file=sys.stderr)
        return 1
    a = ad.read_h5ad(str(H5AD_GOLDEN), backed="r")
    mod = a.var["modality"].astype(str).to_numpy() if "modality" in a.var else None
    if mod is None:
        rna_names = [str(x) for x in a.var_names]
    else:
        rna_names = [str(x) for x in a.var_names[mod == "rna"]]
    a.file.close()
    print(f"fixture RNA genes: {len(rna_names)} (ENSG-keyed)")

    import mygene

    mg = mygene.MyGeneInfo()
    res = mg.querymany(rna_names, scopes="ensembl.gene", fields="symbol",
                       species="human", verbose=False)
    sym: dict[str, str] = {}
    unresolved: list[str] = []
    for r in res:
        q = str(r.get("query"))
        s = r.get("symbol")
        if s:
            sym[q] = str(s)
        else:
            unresolved.append(q)
    # querymany may omit not-found queries entirely; account for them
    unresolved.extend(sorted(set(rna_names) - set(sym)))
    unresolved = sorted(set(unresolved))

    if unresolved:
        print(f"WARNING: {len(unresolved)} ENSG ids unresolved: {unresolved}",
              file=sys.stderr)

    OUT.write_text(json.dumps(sym, indent=1, sort_keys=True) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)}: {len(sym)} entries"
          + (f" ({len(unresolved)} unresolved)" if unresolved else ""))

    # coverage cross-check against the scGPT vocabulary (if available)
    vocab_path = ROOT / "data" / "raw" / "scgpt" / "whole-human" / "vocab.json"
    if vocab_path.exists():
        vocab = json.loads(vocab_path.read_text())
        in_vocab = sum(1 for s in sym.values() if s in vocab)
        print(f"scGPT vocab coverage: {in_vocab}/{len(sym)} symbols in vocab")
    else:
        print(f"(scGPT vocab not present at {vocab_path}; coverage unchecked)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())