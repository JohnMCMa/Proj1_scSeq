# AGENTS.md — project instructions for agents and contributors

Standing policies for this repository. They are non-negotiable defaults; any
deviation must be an explicit, recorded decision (see `docs/WRITUP.md` for
failure cases and `docs/AI_USAGE.md` for AI-assistance provenance).

## Mission

Evaluate how much protein-defined immune structure RNA-only foundation-model
embeddings recover, compared with totalVI using both modalities. Headline
reference: Hao et al. 2021 multimodal PBMC (GSE164378). See `README.md`
(results/limits/figure first) and `docs/WRITUP.md` (one-page write-up).

## Current state — session checkpoint (2026-12-10)

Rewrite this block **in place** as phases complete (it is the fast path for a
resuming session; the durable record is `docs/FINETUNE_PLAN.md` §11 + `docs/WRITUP.md`).

- **Done & pushed (main @ `32f99f1`):** fine-tuning plan v1 (`docs/FINETUNE_PLAN.md`);
  P0 (approved label maps `data/manifests/label_maps/`, MPS calibration
  `results/calibration_mps.json`, `train(train_size=1.0)` recipe fix); P1a
  (`VIAdapter.pretrain/finetune/embed` in `src/scseqfm/models/vi.py`, tests
  `tests/test_models_vi_transfer.py` + `tests/test_gene_space.py`). Suites green:
  `.venv` 113 passed/2 skipped; `.venv-ml` 141 passed.
- **Next — P1b, in order:** (1) label-map loader (small pure module: apply the
  source label column → project L1 via `data/manifests/label_maps/*.yaml`;
  raise on unmapped value) + a `.venv` test; (2) cross-corpus golden fixtures
  via `scripts/make_golden_subset.py` (~2,000 cells each of eryilmaz/indonesia,
  stratified by project-L1 × donor, rare floor 200, SEED) → commit h5ad +
  selection CSV (check sizes are committable); (3) `scripts/run_transfer.py` —
  plan §6 row matrix (R0a/R0b controls; R1–R5 scVI ladder; R6/R7 G3 zero-shot
  on hao-full; R8–R10 totalVI; R11/R12 cross-corpus), 5-seed donor-held-out
  eval reusing `run_evaluation.py` helpers; `results/transfer.json` untracked.
- **Then P2/P3:** overnight MPS run under the **user-approved "Balanced"
  config** (2026-12-10): G3 pretrains at **50 epochs**, R10 = 5 per-seed
  strict 6-donor totalVI refs at 50 epochs each (≈4.0 h total). This overrides
  the plan's 100-ep defaults — record the config in the results JSON.
- **Then P5:** WRITUP "Cross-study transfer — fine-tuning results" vs the plan
  §10 pre-registered criteria (beats 0.827 scVI / 0.924 totalVI on macro-F1
  + rare recall, with seed spread); update WRITUP's "no fine-tuning results
  exist yet" line, README results section, AI_USAGE.
- **Queued after P5 (superseded thread):** repo audit — README staleness
  (results/limits/figure sections) + main.nf/ci.yml drift.
- **Do not re-derive:** F1 ≡ F0 (plan §4.2/Appendix A; verified max |Δz| = 0.0);
  the scvi-tools 1.5.3 transfer-API semantics (vi.py docstring +
  `tests/test_models_vi_transfer.py`: eval mode after fit/load, `is_trained_`
  reset on load, SCVI lr via `plan_kwargs`); corpus gene spaces (plan §3);
  the MPS per-job budgets (`results/calibration_mps.json`). `results/`,
  `models/`, `data/` are untracked — commit metrics (JSON/CSV), not weights.

## Standing policies

### 0. Gating policy (finalized)

- **Symmetric 90% confidence rule**: GMM gating calls a cell +/- only when the
  posterior of the higher-mean component is >= 0.9 (positive) or <= 0.1
  (negative); otherwise **no-call (NaN)**. No-call cells are dropped from L1
  assignment, never guessed. `POSTERIOR_THRESHOLD = 0.9`.
- **Mutually exclusive L1 gates**: each cell maps to at most one category
  (CD4 T, CD8 T, NK, B, Mono, DC, other T) or "unassigned"; contradictions
  (matching >1 category) are unassigned and counted.
- **Preferred clones** (encode only these; ignore + log redundant): CD3-1 (T),
  CD4-2 (CD4), CD8 (CD8), CD56-1 (NK), CD19 (B), CD14 (Mono), CD11c (DC),
  CD45-2 (pan-leukocyte), CD45RA/CD45RO (naive/memory). NK = CD3−CD56+.
  Mono = CD14+. Isotype controls validate the GMM negative mode.

### 1. Seed policy — 20200208, everywhere

- The single random seed for the entire project is **20200208**, defined once
  in `src/scseqfm/config.py` (`SEED`). Every seed-accepting function defaults
  to it: GMM gating, donor/study splits, model init, fixture generation.
- Never hardcode a different seed in library code. Tests that deliberately vary
  the seed (to prove seed-sensitivity) pass it explicitly as an argument.

### 2. Golden fixtures are regression snapshots

- `tests/golden/` holds small synthetic fixtures with committed expected
  outputs. They are the regression baseline: if code behavior changes, tests
  must fail.
- Regenerate with `scripts/make_golden.py` **only** when the scientific spec
  intentionally changes; commit the fixture diff with an explanatory message.
  Never regenerate to "make tests pass" after an accidental regression.
- Tests must never mutate fixtures in place — pipeline outputs go to `tmp_path`
  and are compared against the committed files.
- Float comparisons use tolerance (`np.testing.assert_allclose`, atol=1e-8).
  Byte-exact checksums of float arrays are **not** cross-platform stable
  (LAPACK/BLAS backends differ in the last ULP — macOS Accelerate vs Linux
  OpenBLAS; CI caught this). Never reintroduce exact-byte float assertions.

### 3. Data provenance — nothing large in git

- Raw data never enters git (`data/raw/`, `data/curated/` are gitignored).
  The reproducibility source of truth is
  `data/manifests/datasets.lock.yaml`: source, accession, URL, SHA-256, size,
  assembly, modality, labels, ingest format, notes.
- After downloading any dataset, lock its checksum:
  `python scripts/lock_dataset.py --dataset <name> --path <file>`
- The pipeline verifies checksums before processing; a mismatch is a hard
  error, never a warning to ignore.
- Derived artifacts must be reproducible from locked inputs + committed code
  only. No step may depend on untracked manual edits.

### 3b. Two-environment strategy (test vs ML)

- **`.venv` (Python 3.9)** — the test/CI environment. NumPy/scikit-learn/
  pytest/anndata/scanpy only. No torch/scvi-tools. This is what GitHub Actions
  runs (3.9 + 3.11 matrix) and what `pytest tests/` uses by default. Keeps CI
  fast and validates the deterministic core.
- **`.venv-ml` (Python 3.12)** — the ML environment: scvi-tools 1.5.3,
  torch 2.15.0. scvi-tools ≥1.5 requires Python ≥3.12, so it CANNOT live in the
  3.9 test venv. Model-adapter tests (`tests/test_models_vi.py`) use
  `pytest.importorskip("scvi")` so they SKIP in `.venv` and RUN in `.venv-ml`.
- **Rule:** deterministic core modules stay importable + testable in `.venv`
  (3.9); anything requiring torch/scvi-tools is gated and tested in `.venv-ml`.
  Never add a hard torch/scvi import to a module imported by the 3.9 test path.
- **scvi-tools 1.5.3 API gotcha (verified):** `setup_anndata` must be called
  BEFORE model construction (`SCVI(adata)` raises if the AnnData has no
  manager). And `train(..., shuffle_set_split=False)` is REQUIRED for
  determinism — the default random train/val split makes refits differ even with
  fixed seeds. Both are baked into `VIAdapter.fit`. Same discipline extends to
  `TOTALVI.train`: `early_stopping` and `reduce_lr_on_plateau` default to True
  and must be disabled for the fine-tune recipe — with `reduce_lr_on_plateau`
  on, `train(train_size=1.0, validation_size=0.0)` CRASHES (the plateau
  scheduler requires a validation loader) while the identical scVI call works
  (verified in `scripts/calibrate_mps.py`, 2026-12-10; see docs/WRITUP.md).
  More 1.5.3 gotchas (verified in P1, pinned in
  `tests/test_models_vi_transfer.py`): the generic (SCVI) `train()` has no
  `lr` kwarg — the learning rate is a `TrainingPlan` parameter, passed via
  `plan_kwargs` (passing `lr=` raises in Lightning's Trainer), while
  `TOTALVI.train` keeps an explicit `lr`; `load_query_data` sets
  `is_trained_ = False`, on which `get_latent_representation` raises (a
  load-only "frozen probe" must set the public `model.is_trained = True`);
  the transfer model sits in eval mode after `load_query_data`, but
  `get_latent_representation` never calls `.eval()` itself.

### 4. Determinism and dependency layering

- `core.py`, `harmonize.py`, `splits.py`, `metrics.py`, `gating.py` are pure
  and deterministic: same input → same output. Keep these NumPy/scikit-learn
  only — no torch/scanpy/anndata imports in them.
- Heavy dependencies live behind the adapters in `src/scseqfm/models/` and must
  raise `DependencyMissing` with an actionable message when absent, so the repo
  imports and the test suite runs on a bare machine.
- `deterministic_embed` removes SVD sign ambiguity by convention (largest
  |value| entry of each component made positive). Preserve this if touched.

### 5. Testing and CI

- `pytest tests/` must pass locally before every push. GitHub Actions runs the
  suite on Python 3.9 (ubuntu-24.04) and 3.11 (ubuntu-latest) on every push.
  Python 3.9 is unavailable on the Ubuntu 26.04 runner image — do not "fix"
  the matrix by dropping 3.9; the per-leg `os` pin is intentional.
- Package supports Python >= 3.9: use `from __future__ import annotations`
  before any `X | Y` type syntax.
- New deterministic behavior gets a golden fixture + test in the same commit.

### 6. Documentation duties

- `README.md` leads with results, limits, and a figure, then how to run.
- `docs/AI_USAGE.md` records what AI tools wrote and how it was verified —
  update it whenever AI-assisted code lands.
- `docs/WRITUP.md` collects failure cases; document every surprising finding
  (platform-dependent floats, label-schema quirks, join losses) there.
- `docs/DATA.md` is the data-acquisition guide; keep it in sync with the
  manifest.

## Verified data facts (do not re-derive)

- **Hao et al. 2021 = GSE164378.** RNA: GSM5008737 — 33,538 features keyed by
  gene **symbol** (not Ensembl). ADT: GSM5008738 — exactly **228 antibodies**,
  BioLegend-style names, including isotype controls (Rat-IgG1-1, Rat-IgG1-2,
  Rat-IgG2b, Rag-IgG2c) and redundant clones (CD4-1/CD4-2, CD3-1/CD3-2,
  CD8+CD8a, CD56-1/CD56-2, CD45-1/CD45-2). RNA and ADT barcodes are
  **byte-identical** (161,764 cells, `{lane}_`-prefixed). Cell-level metadata
  (donor P1–P8, celltype.l1/l2/l3, Batch, time) ships as
  `GSE164378_sc.meta.data_3P.csv.gz`; its index equals the barcode list in
  order. A 5' library set (GSM5008740-41-42) and HTO (GSM5008739) also exist.
- **GSE151511 CAR-T**: tarball-of-tarballs. Outer `GSE151511_RAW.tar` contains
  24 `GSM45798xx_acNN_bc_matrix.tar.gz`, one patient each; read with
  `scanpy.read_10x_mtx(dir, prefix="acNN_")` (prefix = sample code + `_`).
  hg19-based; sample→donor mapping and response labels must come from GEO
  sample characteristics (not in the matrix files).
- **CELLxGENE copy of Hao** (`4078abd1-063d-4b35-aa04-324dddf8244e.h5ad`):
  same cellular barcodes as GSE164378 (user-confirmed); RNA-only (no ADT);
  schema 7.1.0 — genes Ensembl-keyed per schema; obs carries `donor_id` (P1–P8),
  the paper's labels as **`celltype.l1` / `celltype.l2` / `celltype.l3`** (DOTS,
  not underscores — l1: 8 classes, l2: 31, l3: 58), `cell_type` (CL terms),
  `lane`, `time`, `Phase`, and QC counts (`nCount_ADT` etc.). The GEO metadata
  CSV is therefore NOT needed for labels. Ingest keeps ALL obs columns (a
  hardcoded keep-list with underscore names silently dropped these once).
- **Eryilmaz 2026 vaccine PBMC collection** (CELLxGENE `5912a204-1095-4ea1-9ab1-362a638fe5a2`,
  JCI Insight doi:10.1172/jci.insight.199245): transfer-learning candidate.
  CELLxGENE API says `suspension_type: nucleus` — **this is a curation error;
  the data is whole-cell** (paper: isolated PBMCs, DOGMA-Seq surface protein,
  Cell Hashing; surface epitopes require intact cells). Verified empirically
  via `scripts/verify_suspension.py` (MT fraction 2.2%, mt-rRNA absent →
  non-3' chemistry; file alone ambiguous, paper decisive). 15 profiled donors
  (of 31 enrolled); All-PBMC h5ad: 354,958 cells × 35,476 genes, Ensembl-keyed,
  RNA-only (no ADT channels hosted). Do not trust the API's suspension_type for
  this collection.
- **Hao et al. 2021 = GSE164378 / CELLxGENE collection
  `b0cf0afa-ec40-4d65-b570-ed4ceacc6813`** ("nygc multimodal pbmc", Hao et al.
  *Cell* 2021, doi:10.1016/j.cell.2021.04.048). Split manifest entries:
  `hao2021_rna_cellxgene` (RNA PRIMARY — Ensembl-keyed, avoids symbol conversion;
  161,764 cells, 20,264 genes — a curated subset of GEO's 33,538),
  `hao2021_adt_geo` (228 antibodies from GSE164378_RAW.tar, flat MTX triplets,
  barcodes byte-identical to RNA), `hao2021_antibody_info_geo` (authoritative
  panel XLSX). Merged via `merges: hao2021_pbmc_multimodal` (join: barcode).
  HTO (GSM5008739) and 5' libraries (GSM5008740-41-42) EXCLUDED. Metadata CSV
  fetched once at ingest as cross-check only. **Naming mismatch**: XLSX panel
  uses underscores (CD3_1), GEO ADT features use hyphens (CD3-1) — normalize
  separator when cross-referencing (see `scripts/parse_antibody_panel.py`,
  `tests/test_antibody_panel.py`).

## Common commands

```bash
pytest tests/ -q                                  # full suite (113 tests)
./.venv/bin/python scripts/make_golden.py          # regenerate synthetic fixtures (intentional spec changes only)
./.venv/bin/python scripts/make_golden_subset.py   # regenerate the real-data golden subset (needs data/curated)
./.venv/bin/python scripts/lock_dataset.py --dataset <name> --path <file>   # lock a downloaded dataset
nextflow run main.nf -resume                       # full pipeline
```

## Repository map

```
src/scseqfm/        core.py harmonize.py splits.py metrics.py gating.py data.py config.py models/
tests/              pytest suite; tests/golden/ = committed regression fixtures
scripts/            make_golden.py, lock_dataset.py
main.nf modules.nf  Nextflow pipeline (ingest → harmonize → embed → evaluate → report)
data/manifests/     datasets.lock.yaml — reproducibility source of truth (committed)
data/raw/            downloaded datasets (gitignored)
docs/               AI_USAGE.md, DATA.md, WRITUP.md
.github/workflows/  ci.yml — pytest matrix on every push
```
