# scSeq Foundation Models: one-page write-up

## Question

How much protein-defined immune structure do RNA-only foundation-model embeddings recover, compared with totalVI using both modalities?

## Approach

- **Data:** Hao et al. 2021 multimodal PBMC reference (CITE-seq, up to 228 antibodies) for headline metrics; subsampled and split by donor. Score against multimodal l1/l2 labels and against labels gated from protein alone (CD4/CD8, naive/memory, NK, B). 1–2 RNA-annotated CELLxGENE datasets for cross-study transfer. GSE151511 CAR-T infusion-product matrices (hg19) for the clinical stretch task.
- **Harmonization:** all datasets mapped to Ensembl gene IDs via one mapping table; shared gene space computed; key immunology markers audited for dropout.
- **Baselines:** scVI/totalVI latent space + logistic regression; CellTypist-style classifier.
- **Foundation models:** Geneformer zero-shot embeddings + light fine-tune on Mac (MPS); scGPT zero-shot if macOS-installable.
- **Evaluation:** donor-grouped splits (no donor leakage) + leave-one-study-out (no batch leakage); macro-F1, rare-type recall (support ≤ 50), expected calibration error, Brier score; cross-study transfer; runtime and memory on Mac.
- **Stretch:** relate embedding-derived cell states in CAR-T products to response labels.

## Results

> **TODO: populate after running the pipeline.**

| Model | Modality | Macro-F1 | Rare-type recall | ECE | Brier | Runtime (Mac) |
|-------|----------|----------|------------------|-----|-------|---------------|
| Geneformer zero-shot | RNA | TODO | TODO | TODO | TODO | TODO |
| Geneformer fine-tune | RNA | TODO | TODO | TODO | TODO | TODO |
| scGPT zero-shot | RNA | TODO | TODO | TODO | TODO | TODO |
| scVI latent + LogReg | RNA | TODO | TODO | TODO | TODO | TODO |
| totalVI latent + LogReg | RNA+ADT | TODO | TODO | TODO | TODO | TODO |
| CellTypist | RNA (markers) | TODO | TODO | TODO | TODO | TODO |

### Cross-study transfer

> **TODO:** train on CELLxGENE study A, test on Hao 2021; report macro-F1 drop.

### CAR-T stretch

> **TODO:** relate embedding-derived cell states (e.g., cytotoxic vs exhausted clusters) to clinical response labels.

## Failure cases

> **TODO: document what went wrong.** e.g.,
> - Geneformer tokenization requires rank-encoded inputs; raw counts must be converted before embedding.
> - hg19 → GRCh38 harmonization dropped N genes; key markers [list] survived / were lost.
> - totalVI training on Mac MPS is slow; consider CPU or cloud GPU for full training.
> - Rare-cell-type recall is sensitive to split seed; report mean ± std over 5 seeds.
> - **Gated labels are model-derived, not ground truth.** Mixture-model gates misclassify cells in the component overlap region (posterior ≈ 0.5); a whole rare population can be mislabeled if its mixture component is small. Mitigation: report metrics against both the paper's l1/l2 labels and the derived gated labels; run the threshold-sensitivity check (`tests/test_gating.py::test_threshold_sensitivity`).
> - **GSE151511 sample→donor mapping is not in the matrix files.** The tarball gives one directory per sample (GSM…_acNN); donor grouping and response labels must be joined from GEO sample characteristics. Until that mapping exists, donor-level splitting on the CAR-T data is sample-level only.

## Seed policy

All random seeds in this project are set to **20200208** (single constant: `scseqfm.config.SEED`). This covers GMM gating (`random_state`), donor/study split shuffling, model initialisation, and fixture generation. Tests that vary the seed to probe seed-sensitivity pass it explicitly.

## Reproducibility

- All code: this repo (MIT license).
- Data: see `data/manifests/datasets.lock.yaml` for accessions, URLs, and SHA-256 checksums.
- Environment: `environment.yml` (conda) or `Dockerfile`.
- CI: GitHub Actions runs golden-data pytest suite on every push.
- AI assistance: see `docs/AI_USAGE.md`.

## Citation

> **TODO:** cite Hao et al. 2021, Geneformer, scGPT, CellTypist, totalVI as appropriate.