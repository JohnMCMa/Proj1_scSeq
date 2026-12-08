# scSeq Foundation Models: RNA-only embedding recovery of protein-defined immune structure

![CI](https://github.com/JohnMCMa/Proj1_scSeq/actions/workflows/ci.yml/badge.svg)

## Headline result

> **TODO: one-sentence finding.** e.g., "Geneformer zero-shot RNA embeddings recover X% of protein-defined immune structure (macro-F1) compared to totalVI using both modalities (Y%), with Z% rare-type recall on donor-held-out splits."

## Limitations

> **TODO: 2–3 bullet points.** e.g.,
> - CAR-T matrices are hg19-based; harmonization to GRCh38 Ensembl IDs drops N genes (see `results/02_harmonize/marker_report.json`).
> - Geneformer fine-tune on Mac (MPS) is slow; zero-shot embeddings used for headline numbers.
> - Cross-study transfer limited to 1–2 CELLxGENE datasets; batch effects may confound.

## Figure

![Results figure](results/figures/headline.png)

> **TODO: generate figure.** Placeholder path above.

---

## What this does

Evaluates how much **protein-defined immune cell structure** an **RNA-only foundation-model embedding** recovers, compared with **totalVI** (which uses both RNA + ADT). Key questions:

1. Can RNA-only embeddings (Geneformer, scGPT) recover CD4/CD8, naive/memory, NK, B-cell labels gated from protein?
2. How much better/worse is this vs totalVI's multimodal latent space?
3. Does the embedding transfer across studies (CELLxGENE → Hao 2021)?
4. Can embedding-derived cell states in CAR-T products (GSE151511) relate to clinical response?

## Data

| Dataset | Source | Modality | Assembly | Labels | Status |
|---------|--------|----------|---------|--------|--------|
| Hao et al. 2021 PBMC | 10x Genomics / totalVI paper | RNA + ADT (up to 228 Abs) | GRCh38 | l1/l2, protein-gated (mixture models, `scseqfm.gating`) | `data/manifests/datasets.lock.yaml` |
| CELLxGENE (1–2 sets) | CELLxGENE Census | RNA | GRCh38 | cell_type | TODO |
| GSE151511 CAR-T | [GSE151511_RAW.tar](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE151nnn/GSE151511/suppl/GSE151511%5FRAW%2Etar) (tar of 24 per-sample tar.gz) | RNA | hg19 | response (stretch) | URL locked; checksum TODO |

**Seed policy:** all random seeds in this project are `20200208` (single constant: `scseqfm.config.SEED`).

**Reproducibility:** Large raw files are NOT committed. The manifest (`data/manifests/datasets.lock.yaml`) records source, accession, URL, SHA-256, size, and labels for each dataset. The pipeline verifies checksums before processing. See `docs/DATA.md` for the full data acquisition guide.

## Quick start

```bash
# 1. Create environment
conda env create -f environment.yml
conda activate scseqfm

# 2. Run golden-data tests (no heavy deps needed)
pytest tests/ -v

# 3. Run the full pipeline (requires data + ML deps)
nextflow run main.nf -resume

# 4. Or use Docker
docker build -t scseqfm .
docker run --rm -v $(pwd)/data:/app/data scseqfm
```

## Project structure

```
src/scseqfm/
  core.py          # deterministic numpy transforms (log1p, SVD embed)
  harmonize.py     # gene symbol -> Ensembl mapping, shared space, marker report
  splits.py        # leak-free donor/study splits
  metrics.py       # macro-F1, rare-type recall, ECE, Brier
  data.py          # dataset manifest loader + checksum verification
  models/          # model adapters (VI, Geneformer, scGPT, CellTypist, LogReg)

tests/
  golden/          # small synthetic fixtures (committed; regression snapshot)
  test_*.py        # pytest suite (48 tests, all passing)

scripts/
  make_golden.py   # regenerate golden fixtures (intentional spec changes only)

main.nf            # Nextflow pipeline entry point
modules.nf         # Nextflow process definitions
nextflow.config    # resource profiles, tracing
```

## Evaluation protocol

- **Splits:** donor-grouped (no donor leakage) + leave-one-study-out (no batch leakage). See `src/scseqfm/splits.py`.
- **Metrics:** macro-F1, rare-type recall (support ≤ 50), expected calibration error, Brier score. See `src/scseqfm/metrics.py`.
- **Baselines:** scVI/totalVI latent + logistic regression; CellTypist marker classifier.
- **Foundation models:** Geneformer zero-shot + light fine-tune; scGPT zero-shot (if macOS-installable).
- **Harmonization:** all datasets mapped to Ensembl IDs via one table; shared gene space reported; key immunology markers audited for dropout.

## CI

GitHub Actions runs the golden-data pytest suite on every push (Python 3.9 + 3.11 matrix). See `.github/workflows/ci.yml`.

## How I used AI coding tools

See `docs/AI_USAGE.md`.

## License

MIT (code). Data licenses per dataset — see `data/manifests/datasets.lock.yaml`.

## Citation

> **TODO:** cite Hao et al. 2021, Geneformer, scGPT, CellTypist, totalVI as appropriate.