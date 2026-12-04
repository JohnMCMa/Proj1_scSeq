/*
 * scseqfm — Nextflow pipeline for single-cell foundation-model evaluation.
 *
 * Stages (spec-driven):
 *   1. INGEST      — load raw datasets, verify checksums against the manifest
 *   2. HARMONIZE   — map all datasets to Ensembl gene IDs via one table
 *   3. EMBED       — run foundation-model / baseline embeddings
 *   4. EVALUATE     — donor/study splits, macro-F1, rare-type recall, calibration
 *   5. REPORT      — write results figures + summary
 *
 * Usage:
 *   nextflow run main.nf -resume
 *   nextflow run main.nf --manifest data/manifests/datasets.lock.yaml
 */

include { ingest; harmonize; embed; evaluate; report } from './modules.nf'

params {
    manifest       = "${projectDir}/data/manifests/datasets.lock.yaml"
    outdir         = "${projectDir}/results"
    gene_mapping   = "${projectDir}/data/reference/gene_mapping.tsv"
    n_components    = 50
    seed           = 20200208  // project-wide seed policy (scseqfm.config.SEED)
    test_fraction  = 0.2
    max_memory     = "16.GB"
    max_cpus       = 4
}

workflow {
    // ── Stage 1: Ingest ────────────────────────────────────────────────── //
    ingest(params.manifest, "${params.outdir}/01_ingest")

    // ── Stage 2: Harmonize ──────────────────────────────────────────────── //
    harmonize(ingest.out.matrices.collect(), params.gene_mapping, "${params.outdir}/02_harmonize")

    // ── Stage 3: Embed ───────────────────────────────────────────────────────── //
    embed(harmonize.out.shared_matrix, params.n_components, params.seed, "${params.outdir}/03_embed")

    // ── Stage 4: Evaluate ─────────────────────────────────────────────────────── //
    evaluate(embed.out.embeddings, ingest.out.labels, harmonize.out.split_labels, params.test_fraction, params.seed, "${params.outdir}/04_evaluate")

    // ── Stage 5: Report ──────────────────────────────────────────────────── //
    report(evaluate.out.metrics, params.outdir)

    workflow.onComplete {
        log.info """
        ═══════════════════════════════════════════════════
         scseqfm pipeline complete
         Duration: ${workflow.duration}
         Output:   ${params.outdir}
        ═══════════════════════════════════════════════════
        """
    }
}