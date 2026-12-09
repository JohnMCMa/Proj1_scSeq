#!/usr/bin/env python3
"""Ingest datasets from the manifest into analysis-ready AnnData objects.

Dispatches on each dataset's ``ingest_format``:
  * ``cellxgene_h5ad`` — load the h5ad, keep raw counts (raw.X -> X), attach
    obs labels (donor_id, cell_type), write a clean h5ad.
  * ``geo_raw_tar``    — extract a flat 10x MTX triplet (GSM..._{MOD}_{3P,5P}-
    {barcodes,features,matrix}.gz) from a GEO series tarball, read with
    scanpy.read_10x_mtx, write h5ad.
  * ``10x_mtx_tar``    — nested tar (CAR-T GSE151511): outer tar -> per-sample
    tar.gz -> mtx files; read each with read_10x_mtx(prefix="<code>_").
  * ``xlsx``            — parse the antibody panel XLSX into a normalized JSON
    fixture (see scripts/parse_antibody_panel.py).

Every ingest verifies the source checksum against the manifest lock before
reading (AGENTS.md policy 3: a mismatch is a hard error).

The Hao et al. multimodal merge (RNA + ADT joined on identical barcodes) is a
separate step (``merge_hao``) because it combines two manifest entries.

Usage:
    python scripts/ingest.py --manifest data/manifests/datasets.lock.yaml \
        --datasets hao2021_rna_cellxgene,hao2021_adt_geo --outdir data/curated
"""

from __future__ import annotations

import argparse
import gzip
import shutil
import sys
import tarfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from scseqfm.data import DatasetManifest, sha256_file  # noqa: E402


def _verify(entry, local: Path, name: str) -> None:
    """Hard-error if the source file doesn't match its locked checksum."""
    if not local.exists():
        raise FileNotFoundError(
            f"{name}: {local} not found. Download via: "
            f"python scripts/fetch_dataset.py --dataset {name} --lock"
        )
    if entry.sha256:
        actual = sha256_file(local)
        if actual != entry.sha256:
            raise ValueError(
                f"{name}: checksum mismatch\n  expected {entry.sha256}\n  actual   {actual}"
            )
        print(f"  OK: {name} checksum verified ({actual[:16]}...)")
    else:
        print(f"  WARN: {name} has no locked checksum — cannot verify", file=sys.stderr)


def _read_mtx_triplet(barcodes: Path, features: Path, matrix: Path, prefix: str):
    """Read a 10x MTX triplet (gzipped or plain) into an AnnData.

    scanpy.read_10x_mtx expects standard names (matrix.mtx[.gz],
    barcodes.tsv[.gz], features.tsv[.gz] or genes.tsv[.gz]) in a directory.
    We stage the GEO-named files into a temp directory with standard names.
    """
    import scanpy as sc
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        # stage with standard 10x names
        shutil.copy2(barcodes, tdp / "barcodes.tsv.gz")
        # features may be .tsv.gz or .tsv; scanpy accepts features.tsv[.gz]
        shutil.copy2(features, tdp / "features.tsv.gz")
        shutil.copy2(matrix, tdp / "matrix.mtx.gz")
        adata = sc.read_10x_mtx(tdp, prefix=prefix, var_names="gene_symbols")
    adata.obs_names_make_unique()
    return adata


def ingest_cellxgene_h5ad(entry, local: Path, name: str, outdir: Path) -> dict:
    """Load a CELLxGENE h5ad, promote raw.X -> X, keep ALL obs columns.

    Keeps every obs column (the obs is small relative to X; filtering it risks
    silently dropping key labels — e.g. the Hao file's ``celltype.l1/l2/l3``
    use DOTs, not underscores). Object-dtype columns are coerced to str for
    h5py write safety.
    """
    import anndata as ad

    adata = ad.read_h5ad(local, backed="r")
    n_obs, n_vars = adata.n_obs, adata.n_vars
    # promote raw counts to X if present (schema: raw_data_location = raw.X)
    if adata.raw is not None:
        adata = ad.read_h5ad(local)  # full load to access raw
        adata.X = adata.raw.X.copy()
        del adata.raw
    else:
        adata = ad.read_h5ad(local)
    # keep ALL obs columns; coerce object dtype to str for h5py safety
    obs = adata.obs.copy()
    for col in obs.columns:
        if obs[col].dtype == object:
            obs[col] = obs[col].astype(str)
    obs["dataset"] = name
    out = outdir / f"{name}.h5ad"
    ad.AnnData(X=adata.X, obs=obs, var=adata.var).write_h5ad(out)
    return {"dataset": name, "n_cells": n_obs, "n_genes": n_vars,
            "obs_columns": list(obs.columns)}


def ingest_geo_raw_tar(entry, local: Path, name: str, outdir: Path,
                       gsm_pattern: str = "GSM5008738_ADT_3P") -> dict:
    """Extract a flat 10x MTX triplet from a GEO series tarball and read it.

    ``gsm_pattern`` selects the triplet members (e.g. "GSM5008738_ADT_3P").
    The tar members are named {pattern}-{barcodes,features,matrix}.tsv/mtx.gz.
    """
    import anndata as ad

    outdir.mkdir(parents=True, exist_ok=True)
    members: dict[str, Path] = {}
    with tarfile.open(local) as tar:
        for member in tar.getmembers():
            base = Path(member.name).name
            if base.startswith(gsm_pattern):
                # extract to a temp dir
                suffix = base[len(gsm_pattern):].lstrip("-")  # e.g. "barcodes.tsv.gz"
                dest = outdir / "_stage" / suffix
                dest.parent.mkdir(parents=True, exist_ok=True)
                with tar.extractfile(member) as src, open(dest, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                members[suffix.split(".")[0]] = dest  # key = barcodes/features/matrix

    required = {"barcodes", "features", "matrix"}
    missing = required - set(members)
    if missing:
        raise ValueError(f"{name}: missing MTX triplet components {missing} in tar "
                         f"(looked for pattern {gsm_pattern!r})")

    adata = _read_mtx_triplet(members["barcodes"], members["features"],
                               members["matrix"], prefix="")
    adata.obs["dataset"] = name
    out = outdir / f"{name}.h5ad"
    adata.write_h5ad(out)
    # clean staging
    shutil.rmtree(outdir / "_stage", ignore_errors=True)
    return {"dataset": name, "n_cells": adata.n_obs, "n_genes": adata.n_vars,
            "obs_columns": list(adata.obs.columns)}


def ingest_10x_mtx_tar(entry, local: Path, name: str, outdir: Path) -> dict:
    """Nested tar (CAR-T GSE151511): outer tar -> per-sample tar.gz -> mtx."""
    import scanpy as sc

    samples_dir = outdir / "samples" / name
    samples_dir.mkdir(parents=True, exist_ok=True)
    meta_rows = []
    with tarfile.open(local) as outer:
        for member in outer.getmembers():
            if not member.name.endswith(".tar.gz"):
                continue
            inner_path = samples_dir / Path(member.name).name
            with outer.extractfile(member) as src, open(inner_path, "wb") as dst:
                shutil.copyfileobj(src, dst)
            with tarfile.open(inner_path) as inner:
                inner.extractall(samples_dir)
            inner_path.unlink()

    for sample_dir in sorted(samples_dir.iterdir()):
        if not sample_dir.is_dir():
            continue
        # sample code from directory name, e.g. "GSM4579891_ac01_bc_matrix" -> "ac01"
        parts = sample_dir.name.split("_")
        sample_code = parts[1] if len(parts) >= 2 and parts[0].startswith("GSM") else sample_dir.name
        adata = sc.read_10x_mtx(sample_dir, prefix=sample_code + "_", var_names="gene_symbols")
        adata.obs_names_make_unique()
        adata.obs["sample"] = sample_code
        adata.obs["dataset"] = name
        adata.write_h5ad(outdir / f"{name}__{sample_code}.h5ad")
        meta_rows.append({"dataset": name, "sample": sample_code,
                          "n_cells": adata.n_obs, "n_genes": adata.n_vars})
    return {"dataset": name, "samples": meta_rows}


def ingest_xlsx(entry, local: Path, name: str, outdir: Path) -> dict:
    """Parse the antibody panel XLSX into a normalized JSON fixture."""
    sys.path.insert(0, str(ROOT / "scripts"))
    from parse_antibody_panel import parse_panel  # type: ignore
    import json

    outdir.mkdir(parents=True, exist_ok=True)
    panel = parse_panel(local)
    out = outdir / f"{name}.json"
    with out.open("w") as fh:
        json.dump(panel, fh, indent=1, sort_keys=True)
    return {"dataset": name, "n_entries": len(panel)}


HANDLERS = {
    "cellxgene_h5ad": ingest_cellxgene_h5ad,
    "geo_raw_tar": ingest_geo_raw_tar,
    "10x_mtx_tar": ingest_10x_mtx_tar,
    "xlsx": ingest_xlsx,
}


def merge_hao(manifest: DatasetManifest, outdir: Path,
              rna_name: str = "hao2021_rna_cellxgene",
              adt_name: str = "hao2021_adt_geo") -> dict:
    """Merge Hao RNA (CELLxGENE) + ADT (GEO) on identical barcodes.

    Produces a single totalVI-ready AnnData whose X is the **combined feature
    space** (RNA genes | ADT antibodies, side by side) with a ``var["modality"]``
    column marking each feature. RNA provides obs labels (donor_id, cell_type);
    ADT provides the antibody counts. Barcodes are byte-identical (verified),
    so the join is exact; we still report any loss.

    Note: ADT is NOT stored as an anndata ``layer`` of the RNA object — layers
    must match the parent's var shape, and RNA (20,264 genes) vs ADT (228
    antibodies) are different feature spaces. The combined-X representation is
    what scvi-tools totalVI expects for CITE-seq.
    """
    import anndata as ad
    import pandas as pd
    from scipy import sparse

    rna_path = outdir / f"{rna_name}.h5ad"
    adt_path = outdir / f"{adt_name}.h5ad"
    if not rna_path.exists() or not adt_path.exists():
        raise FileNotFoundError("ingest both Hao RNA and ADT first")

    rna = ad.read_h5ad(rna_path)
    adt = ad.read_h5ad(adt_path)

    rna_bc = rna.obs_names.astype(str)
    adt_bc = adt.obs_names.astype(str)
    rna_set, adt_set = set(rna_bc), set(adt_bc)
    shared = rna_set & adt_set
    n_rna_only = len(rna_set - adt_set)
    n_adt_only = len(adt_set - rna_set)

    # align ADT to RNA barcode order (RNA is primary)
    adt_aligned = adt[rna_bc.tolist()].copy()

    # combined X: RNA genes | ADT antibodies (side by side)
    X_rna = sparse.csr_matrix(rna.X)
    X_adt = sparse.csr_matrix(adt_aligned.X)
    X_combined = sparse.hstack([X_rna, X_adt], format="csr")

    # var: concatenate, with a modality marker. Coerce object-dtype columns to
    # str so h5py can write them (mixed-type object columns raise on write).
    var_rna = rna.var.copy(); var_rna["modality"] = "rna"
    var_adt = adt_aligned.var.copy(); var_adt["modality"] = "adt"
    var_combined = pd.concat([var_rna, var_adt])
    for col in var_combined.columns:
        if var_combined[col].dtype == object:
            var_combined[col] = var_combined[col].astype(str)

    obs = rna.obs.copy()
    obs["dataset"] = rna_name + "+adt"

    out = outdir / "hao2021_pbmc_multimodal.h5ad"
    ad.AnnData(X=X_combined, obs=obs, var=var_combined).write_h5ad(out)
    return {
        "n_cells": rna.n_obs,
        "n_rna_genes": X_rna.shape[1],
        "n_adt_features": X_adt.shape[1],
        "n_combined_features": X_combined.shape[1],
        "n_shared_barcodes": len(shared),
        "n_rna_only": n_rna_only, "n_adt_only": n_adt_only,
        "out": str(out),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--manifest", default=str(ROOT / "data/manifests/datasets.lock.yaml"))
    ap.add_argument("--datasets", default="", help="comma-separated dataset names (default: all with a local file)")
    ap.add_argument("--outdir", default=str(ROOT / "data/curated"))
    ap.add_argument("--merge-hao", action="store_true", help="also merge Hao RNA+ADT")
    args = ap.parse_args()

    manifest = DatasetManifest.load(args.manifest, root=ROOT)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    names = [n.strip() for n in args.datasets.split(",") if n.strip()] if args.datasets else manifest.names()
    results = []
    for name in names:
        if name not in manifest.entries:
            print(f"ERROR: unknown dataset {name!r}", file=sys.stderr)
            continue
        entry = manifest.get(name)
        fmt = manifest.ingest_format(name)
        local = manifest.resolve_local(name)
        if not local.exists():
            print(f"SKIP {name}: no local file ({local})", file=sys.stderr)
            continue
        _verify(entry, local, name)
        handler = HANDLERS.get(fmt)
        if handler is None:
            print(f"SKIP {name}: no handler for ingest_format {fmt!r}", file=sys.stderr)
            continue
        print(f"Ingesting {name} (format={fmt}) ...")
        res = handler(entry, local, name, outdir)
        results.append(res)
        print(f"  -> {res}")

    if args.merge_hao:
        print("Merging Hao RNA+ADT ...")
        res = merge_hao(manifest, outdir)
        results.append({"merge": "hao2021_pbmc_multimodal", **res})
        print(f"  -> {res}")

    print(f"\nIngested {len(results)} dataset(s) into {outdir}")


if __name__ == "__main__":
    main()