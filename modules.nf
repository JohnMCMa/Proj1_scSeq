/*
 * scseqfm — Nextflow module definitions.
 *
 * Each process wraps a stage of the pipeline. Processes are tagged for resource
 * profiling and -resume caching.
 */

// ── 1. Ingest ────────────────────────────────────────────────────────────── //
process ingest {
    tag "ingest"
    label "low_memory"

    input:
    val manifest_path
    val outdir

    output:
    path("${outdir}/*.h5ad"), emit: matrices
    path("${outdir}/sample_metadata.csv"), emit: labels

    script:
    """
    #!/usr/bin/env python3
    import sys
    from scseqfm.data import DatasetManifest, sha256_file
    from pathlib import Path

    manifest = DatasetManifest.load("${manifest_path}")
    outdir = Path("${outdir}")
    outdir.mkdir(parents=True, exist_ok=True)
    meta_rows = []

    for name in manifest.names():
        entry = manifest.get(name)
        fmt = manifest.ingest_format(name)
        local = manifest.resolve_local(name)

        if not local.exists():
            print(f"ERROR: {local} not found. Download via manifest URL "
                  f"({entry.url or 'see docs/DATA.md'}).", file=sys.stderr)
            sys.exit(1)

        if entry.sha256:
            actual = sha256_file(local)
            if actual != entry.sha256:
                print(f"ERROR: checksum mismatch for {name}", file=sys.stderr)
                sys.exit(1)
            print(f"OK: {name} checksum verified ({actual[:16]}...)")
        else:
            print(f"WARN: {name} has no locked checksum — cannot verify")

        if fmt == "10x_mtx_tar":
            # Nested structure: outer tar -> per-sample tar.gz
            # (e.g. GSM4579891_ac01_bc_matrix.tar.gz) -> mtx files.
            # Each inner tarball holds ONE patient/sample; the scanpy prefix
            # for read_10x_mtx is the sample code with a trailing underscore
            # (e.g. "ac01_").
            import tarfile
            import scanpy as sc

            samples_dir = outdir / "samples" / name
            samples_dir.mkdir(parents=True, exist_ok=True)
            with tarfile.open(local) as outer:
                for member in outer.getmembers():
                    if not member.name.endswith(".tar.gz"):
                        continue
                    # extract inner tarball
                    inner_path = samples_dir / Path(member.name).name
                    with outer.extractfile(member) as src, open(inner_path, "wb") as dst:
                        dst.write(src.read())
                    # inner tarball contains the mtx files for one sample
                    with tarfile.open(inner_path) as inner:
                        inner.extractall(samples_dir)
                    inner_path.unlink()  # remove intermediate tar.gz

            # each extracted directory is a 10x mtx matrix directory
            for sample_dir in sorted(samples_dir.iterdir()):
                if not sample_dir.is_dir():
                    continue
                # sample code = directory name minus any GSM prefix, e.g. "ac01"
                sample_code = sample_dir.name.split("_")[-1] if "_" in sample_dir.name else sample_dir.name
                adata = sc.read_10x_mtx(sample_dir, prefix=sample_code + "_", var_names="gene_symbols")
                adata.obs_names_make_unique()
                adata.obs["sample"] = sample_code
                adata.obs["dataset"] = name
                adata.write_h5ad(outdir / f"{name}__{sample_code}.h5ad")
                meta_rows.append({"dataset": name, "sample": sample_code,
                                  "n_cells": adata.n_obs, "n_genes": adata.n_vars})
        else:
            # default: copy through (h5ad or other formats handled downstream)
            import shutil
            shutil.copy2(local, outdir / f"{name}.h5ad")
            meta_rows.append({"dataset": name, "sample": "", "n_cells": "", "n_genes": ""})

    # sample metadata table: the unit for donor/study splits and the
    # CAR-T response-label join (sample -> donor mapping to be confirmed
    # from GEO sample characteristics)
    import pandas as pd
    pd.DataFrame(meta_rows).to_csv(outdir / "sample_metadata.csv", index=False)
    """
}

// ── 2. Harmonize ─────────────────────────────────────────────────────────── //
process harmonize {
    tag "harmonize"
    label "medium_memory"

    input:
    path matrices
    val gene_mapping
    val outdir

    output:
    path("${outdir}/shared_matrix.h5ad"), emit: shared_matrix
    path("${outdir}/split_labels.csv"), emit: split_labels

    script:
    """
    #!/usr/bin/env python3
    import sys
    import numpy as np
    import pandas as pd
    from scseqfm.harmonize import GeneMapping, harmonize_matrix, shared_gene_space, marker_report
    from pathlib import Path

    mapping = GeneMapping.from_table("${gene_mapping}")
    print(f"Loaded gene mapping: {mapping.n_symbols} symbols")

    outdir = Path("${outdir}")
    outdir.mkdir(parents=True, exist_ok=True)

    # Load each matrix, harmonize, compute shared space
    matrices = []
    gene_lists = []
    for f in sorted(Path("${outdir}").glob("*.h5ad")):
        # TODO: load h5ad; for now expect CSV sidecar
        csv = f.with_suffix(".csv")
        if csv.exists():
            df = pd.read_csv(csv, index_col=0)
            matrices.append(df.to_numpy())
            gene_lists.append(list(df.columns))

    if not matrices:
        print("ERROR: no matrices found", file=sys.stderr)
        sys.exit(1)

    shared, counts = shared_gene_space(matrices, gene_lists, mapping)
    print(f"Shared gene space: {len(shared)} Ensembl IDs")

    report = marker_report(shared, mapping)
    print(f"Key markers present: {len(report['present'])}/{len(report['present'])+len(report['absent'])}")
    if report["absent"]:
        print(f"  ABSENT: {report['absent']}")

    # TODO: write shared_matrix.h5ad and split_labels.csv
    pd.DataFrame({"shared_ensembl": shared}).to_csv(outdir / "shared_genes.csv", index=False)
    """
}

// ── 3. Embed ──────────────────────────────────────────────────────────────── //
process embed {
    tag "embed"
    label "high_memory"

    input:
    path shared_matrix
    val n_components
    val seed
    val outdir

    output:
    path("${outdir}/embeddings/"), emit: embeddings

    script:
    """
    #!/usr/bin/env python3
    import numpy as np
    from scseqfm.core import deterministic_embed, log1p_normalize
    from pathlib import Path

    outdir = Path("${outdir}")
    outdir.mkdir(parents=True, exist_ok=True)

    # Load shared matrix
    # TODO: load h5ad; for now expect CSV
    mat = np.loadtxt("shared_matrix.csv", delimiter=",", skiprows=1)
    normalized = log1p_normalize(mat)
    embed = deterministic_embed(normalized, n_components=${n_components})

    np.savetxt(outdir / "embedding.csv", embed, delimiter=",")
    print(f"Embedding shape: {embed.shape}")
    """
}

// ── 4. Evaluate ───────────────────────────────────────────────────────────── //
process evaluate {
    tag "evaluate"
    label "medium_memory"

    input:
    path embeddings
    path labels
    path split_labels
    val test_fraction
    val seed
    val outdir

    output:
    path("${outdir}/metrics/"), emit: metrics

    script:
    """
    #!/usr/bin/env python3
    import numpy as np
    import pandas as pd
    from scseqfm.metrics import macro_f1, rare_type_recall, expected_calibration_error, brier_score
    from scseqfm.splits import donor_split, study_split
    from pathlib import Path

    outdir = Path("${outdir}/metrics")
    outdir.mkdir(parents=True, exist_ok=True)
    print("Evaluate stage: placeholder (wire real metrics here)")
    """
}

// ── 5. Report ─────────────────────────────────────────────────────────────── //
process report {
    tag "report"
    label "low_memory"

    input:
    path eval_results
    val outdir

    output:
    path("${outdir}/figures/"), emit: figures

    script:
    """
    #!/usr/bin/env python3
    from pathlib import Path

    outdir = Path("${outdir}/figures")
    outdir.mkdir(parents=True, exist_ok=True)
    print("Report stage: placeholder (generate figures here)")
    """
}