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
    path("${outdir}/*_labels.csv"), emit: labels

    script:
    """
    #!/usr/bin/env python3
    import sys
    from scseqfm.data import DatasetManifest, sha256_file
    from pathlib import Path

    manifest = DatasetManifest.load("${manifest_path}")
    outdir = Path("${outdir}")
    outdir.mkdir(parents=True, exist_ok=True)

    for name in manifest.names():
        entry = manifest.get(name)
        local = manifest.resolve_local(name)

        if not local.exists():
            print(f"ERROR: {local} not found. Download via manifest URL.", file=sys.stderr)
            sys.exit(1)

        if entry.sha256:
            actual = sha256_file(local)
            if actual != entry.sha256:
                print(f"ERROR: checksum mismatch for {name}", file=sys.stderr)
                sys.exit(1)
            print(f"OK: {name} checksum verified ({actual[:16]}...)")
        else:
            print(f"WARN: {name} has no locked checksum — cannot verify")

        # TODO: convert raw format to h5ad; for now copy through
        import shutil
        shutil.copy2(local, outdir / f"{name}.h5ad")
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