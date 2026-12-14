# scSeq Foundation Models: RNA-only embedding recovery of protein-defined immune structure

![CI](https://github.com/JohnMCMa/Proj1_scSeq/actions/workflows/ci.yml/badge.svg)

## Headline result

On a donor-held-out split of the Hao et al. 2021 multimodal PBMC reference
(2,001 cells, 8 donors, 5-seed mean ± std), **RNA-only scVI embeddings recover
82.7% macro-F1 of the protein-defined cell-type structure, vs 92.4% for totalVI
using both RNA + ADT** — a +9.7-point gain from adding protein, with rare-type
recall +11.8 points (0.769 → 0.887). Marker-positive GMM gating of the protein
channels alone reaches only 0.457, collapsing on exclusion-defined classes
(DC/other). Full table, protocol, and cross-study transfer plan in
[`docs/WRITUP.md`](docs/WRITUP.md).

## Cross-study transfer (2026-12-11)

The R0a–R12 transfer row matrix (Eryilmaz 2026 + Indonesia → the Hao golden
subset, 5 seeds, MPS) has been run and transcribed. Full row table + pre-registered
§11 criteria verdicts: [`docs/TRANSFER_RESULTS.md`](docs/TRANSFER_RESULTS.md) and the
WRITUP "Cross-study transfer" section. The run reproduces the registered anchors
(R0a scVI-from-scratch **0.8244**, R0b totalVI-from-scratch **0.9264**). Mechanical
verdict: **no scVI fine-tune variant beats its from-scratch anchor** (Q1 = "no"; the
§11 negative result stands; gap-closure −17.2%). The scientific Q1–Q5 narrative is the
researcher's — see the WRITUP placeholder.

## Limitations

- **Headline RNA-only arm is scVI; the Geneformer fine-tune ladder now beats it (2026-12-13).**
  The headline comparison is scVI (RNA-only VAE) vs totalVI; the Geneformer V2-104M
  zero-shot embedding row (0.818 ± 0.038 macro-F1, 5 seeds) and the scGPT zero-shot
  row (0.749 ± 0.025 macro-F1, 5 seeds, CPU — the MPS nested-tensor mask op is
  unimplemented on MPS) are run and recorded in `docs/WRITUP.md`. The user-launched
  **Geneformer fine-tune ladder G0–G3 is run** (CPU, ~39 min): **G3 (full fine-tune)
  = 0.852 ± 0.034 — the project's best RNA-only macro-F1** (scVI 0.827, Geneformer
  zero-shot 0.818, scGPT 0.749); criterion 2 ("fine-tune helps") passes; gap-closure
  +31.8% (first positive number in the project); criterion 1 (|G1−G0| ≤ 0.02) fails
  by 0.0024 — recorded verbatim. The scientific narrative is the researcher's.
- **Cross-study transfer run + transcribed (2026-12-11), but the scVI arm is a negative
  result.** The R0a–R12 row matrix is in [`docs/TRANSFER_RESULTS.md`](docs/TRANSFER_RESULTS.md);
  no scVI fine-tune variant beats its from-scratch anchor (Q1 = "no"). The Q1–Q5 scientific
  narrative is pending (researcher).
- **Gated labels are model-derived, not ground truth.** Mixture-model gating misclassifies
  cells in the component-overlap region; metrics are reported against both the author's l1/l2
  labels and derived gated labels (`docs/WRITUP.md`, gating section).
- **CAR-T stretch task (GSE151511): groundwork done, analysis not started.** The sample→response
  mapping is extracted from GEO and committed (`data/manifests/car_t_gse151511_samples.csv`:
  24 patients, donor = sample 1:1; response CR 9 / PD 13 / PR 1 / NE 1). Remaining: hg19→GRCh38
  harmonization + marker audit, embedding, response association.

## Figure

> **TODO:** headline figure (scVI vs totalVI macro-F1 / rare-type recall on the
> donor-held-out split). Placeholder path below; generate before first public push.

![Results figure](results/figures/headline.png)

---

## What this does

Evaluates how much **protein-defined immune cell structure** an **RNA-only embedding** recovers, compared with **totalVI** (which uses both RNA + ADT). The headline RNA-only arms so far: **scVI** (RNA-only VAE), **Geneformer V2-104M zero-shot** (first row 2026-12-13) and **scGPT zero-shot** (first row 2026-12-14); the Geneformer light fine-tune ladder (G0–G3) is **run** (2026-12-13; G3 = 0.852, the best RNA-only number so far — `docs/GF_FINETUNE_SPEC.md`, WRITUP §"Geneformer fine-tune ladder"). Key questions:

1. Can RNA-only embeddings recover CD4/CD8, naive/memory, NK, B-cell labels gated from protein? (scVI + Geneformer + scGPT zero-shot run; Geneformer fine-tune ladder run — G3 = 0.852.)
2. How much better/worse is this vs totalVI's multimodal latent space?
3. Does the embedding transfer across studies (CELLxGENE → Hao 2021)?
4. Can embedding-derived cell states in CAR-T products (GSE151511) relate to clinical response?

## Data

| Dataset | Source | Modality | Assembly | Labels | Status |
|---------|--------|----------|---------|--------|--------|
| Hao et al. 2021 PBMC (headline) | GEO GSE164378 / CELLxGENE `b0cf0afa` | RNA + ADT (228 Abs) | GRCh38 (Ensembl) | author l1/l2/l3 + protein-gated (`scseqfm.gating`) | locked (SHA-256 in manifest) |
| Eryilmaz 2026 vaccine PBMC | CELLxGENE `5912a204` | RNA (354,958 × 35,476) | GRCh38 (Ensembl) | `celltype.l1` (whole-cell; API `suspension_type` is wrong) | locked |
| Fachrul et al. Indonesia PBMC | CELLxGENE `d1e0e64d` | RNA (199 donors) | GRCh38 (Ensembl) | 13 cell types | locked |
| GSE151511 CAR-T | [GSE151511_RAW.tar](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE151nnn/GSE151511/suppl/GSE151511%5FRAW%2Etar) (tar of 24 per-sample tar.gz) | RNA | hg19 | response (stretch) | URL locked; checksum in manifest |

**Seed policy:** all random seeds in this project are `20200208` (single constant: `scseqfm.config.SEED`).

**Reproducibility:** Large raw files are NOT committed. The manifest (`data/manifests/datasets.lock.yaml`) records source, accession, URL, SHA-256, size, and labels for each dataset. The pipeline verifies checksums before processing. See `docs/DATA.md` for the full data acquisition guide.

## Quick start

The working evaluation path is the two-venv + Python-scripts setup (see
`AGENTS.md` policy 3b). The Nextflow pipeline and Docker files are scaffolding
for a future containerised run; their harmonize/embed/evaluate/report stages are
still placeholders.

```bash
# 1a. Deterministic-core test env (Python 3.9; no torch/scvi-tools)
python3.9 -m venv .venv && ./.venv/bin/pip install -e ".[dev]"

# 1b. ML env (Python 3.12; scvi-tools 1.5.3 + torch) — needed for model tests
python3.12 -m venv .venv-ml && ./.venv-ml/bin/pip install -e ".[dev]" scvi-tools

# 2. Run the deterministic test suite (fast; skips scvi-gated tests in .venv)
./.venv/bin/python -m pytest tests/ -q

# 3. Headline evaluation on the golden subset (donor-held-out, 5 seeds)
./.venv-ml/bin/python scripts/run_evaluation.py --seeds 5

# 4. Cross-study transfer row matrix (long; user-launched — see AGENTS.md)
./.venv-ml/bin/python scripts/run_transfer.py --rows all --seeds 5 --device mps

# 5. Geneformer fine-tune ladder G0–G3 (~42 min on CPU; run 2026-12-13)
./.venv-ml/bin/python scripts/run_gf_finetune.py --seeds 5 --device cpu
```

`environment.yml` (conda) and `Dockerfile` exist for a containerised run but are
not the primary path; the Nextflow pipeline (`main.nf`) is a skeleton.

## Project structure

```
src/scseqfm/
  core.py          # deterministic numpy transforms (log1p, SVD embed)
  harmonize.py     # gene symbol -> Ensembl mapping, shared space, marker report
  splits.py        # leak-free donor/study splits
  metrics.py       # macro-F1, rare-type recall, ECE, Brier
  gating.py        # GMM gating of protein channels (symmetric 90% rule)
  label_maps.py    # cross-corpus label vocabulary mapping
  data.py          # dataset manifest loader + checksum verification
  config.py        # project-wide constants (SEED, POSTERIOR_THRESHOLD)
  models/vi.py     # SCVI/totalVI adapter (scvi-tools)
  models/geneformer.py  # Geneformer V2-104M adapter (zero-shot + G0–G3 fine-tune ladder); models/scgpt.py (zero-shot)
  tokenize.py       # deterministic port of the official Geneformer tokenizer (rank encoding)

tests/
  golden/          # committed regression fixtures (synthetic + real-data subset)
  test_*.py        # pytest suite (170 in .venv py3.9; 237 in .venv-ml py3.12)

scripts/
  make_golden.py / make_golden_subset.py   # regenerate golden fixtures
  run_evaluation.py / run_transfer.py      # evaluation drivers (donor split / row matrix)
  run_gf_finetune.py / calibrate_gf.py    # Geneformer G0–G3 ladder + calibration
  lock_dataset.py / fetch_dataset.py        # data provenance + checksum locking
  parse_antibody_panel.py / verify_suspension.py / calibrate_mps.py / ingest.py
  transcribe_transfer.py / fix_stale_seeds.py  # P5 transcription + stale-seed cleanup

main.nf / modules.nf / nextflow.config    # Nextflow pipeline (skeleton — see note below)
data/manifests/datasets.lock.yaml          # reproducibility source of truth (committed)
docs/                                      # AI_USAGE.md, DATA.md, WRITUP.md, FINETUNE_PLAN.md, GF_FINETUNE_SPEC.md, TRANSFER_RESULTS.md
.github/workflows/ci.yml                    # pytest matrix (py3.9 ubuntu-24.04 / py3.11)
```

## Evaluation protocol

- **Splits:** donor-grouped (no donor leakage) + leave-one-study-out (no batch leakage). See `src/scseqfm/splits.py`.
- **Metrics:** macro-F1, rare-type recall (support ≤ 50), expected calibration error, Brier score. See `src/scseqfm/metrics.py`.
- **Baselines (implemented):** scVI/totalVI latent + logistic regression (`src/scseqfm/models/vi.py`); GMM protein gating (`src/scseqfm/gating.py`). CellTypist marker classifier is planned, not yet implemented.
- **Foundation models:** Geneformer V2-104M **zero-shot row run** (0.818 ± 0.038 macro-F1, 5 seeds — `src/scseqfm/models/geneformer.py`, deterministic on CPU) and the **fine-tune ladder G0–G3 run** (2026-12-13, user-launched CPU ~39 min: G3 = 0.852 ± 0.034, the project's best RNA-only macro-F1 — `scripts/run_gf_finetune.py`, `docs/GF_FINETUNE_SPEC.md`, WRITUP §"Geneformer fine-tune ladder"); **scGPT zero-shot row run** (0.749 ± 0.025, 2026-12-14, CPU-only — `src/scseqfm/models/scgpt.py`) — see `docs/FINETUNE_PLAN.md`.
- **Harmonization:** all datasets mapped to Ensembl IDs via one table; shared gene space reported; key immunology markers audited for dropout.

## CI

GitHub Actions runs the golden-data pytest suite on every push (Python 3.9 + 3.11 matrix). See `.github/workflows/ci.yml`.

## How I used AI coding tools

See `docs/AI_USAGE.md`.

## License

MIT (code). Data licenses per dataset — see `data/manifests/datasets.lock.yaml`.

## Citation

> **TODO:** cite Hao et al. 2021, Geneformer, scGPT, CellTypist, totalVI as appropriate.