# How I used AI coding tools

## What the assistant wrote

## What the assistant wrote

- **Project scaffolding:** directory layout, `.gitignore`, `pyproject.toml`, `environment.yml`, `Dockerfile`, CI workflow (`.github/workflows/ci.yml`).
- **Deterministic core modules:** `src/scseqfm/core.py` (log1p normalize, SVD embedding), `harmonize.py` (gene symbol → Ensembl mapping, shared gene space, marker dropout report), `splits.py` (donor/study leak-free splits), `metrics.py` (macro-F1, rare-type recall, ECE, Brier), `data.py` (dataset manifest + checksum verification).
- **Protein gating:** `src/scseqfm/gating.py` — per-marker 2-component Gaussian mixture (scikit-learn `GaussianMixture`) on log1p-transformed ADT counts → **three-state calls** (positive / negative / no-call-NaN) via a symmetric 90% confidence rule; degenerate-channel fallback; panel-level gating; **mutually exclusive L1 assignment** (`gate_l1_labels`) with preferred-clone encoding (`PREFERRED_CLONES`: CD3-1, CD4-2, CD8, CD56-1, CD19, CD14, CD11c, CD45-2, CD45RA/RO) and isotype negative-mode validation.
- **Seed policy:** `src/scseqfm/config.py` — single project-wide seed (20200208) used as the default for gating, splits, model init, and fixture generation.
- **Model adapter interfaces:** `src/scseqfm/models/__init__.py` — uniform `fit`/`embed`/`predict_proba` interface for scVI/totalVI, Geneformer, scGPT, CellTypist, logistic regression; dependency-gated so the repo imports on a bare machine.
- **scVI/totalVI adapter:** `src/scseqfm/models/vi.py` — `VIAdapter(modality='rna'|'multimodal')` wrapping scvi-tools 1.5.3 SCVI/TOTALVI. Verified against the installed API: `setup_anndata` BEFORE model construction; totalVI expects ADT in `obsm['protein']` (RNA in X); `shuffle_set_split=False` for determinism. Seeds (torch/numpy/lightning) set to the project seed (20200208). Tests gated with `pytest.importorskip("scvi")` so they skip in the 3.9 test venv and run in `.venv-ml` (Python 3.12).
- **Golden test harness:** `tests/` (58 tests), `scripts/make_golden.py` (fixture generator incl. synthetic bimodal gating channels), `tests/golden/` (committed synthetic fixtures).
- **Nextflow pipeline:** `main.nf`, `modules.nf`, `nextflow.config` — 5-stage workflow (ingest → harmonize → embed → evaluate → report) with resource labels and tracing; ingest dispatches on `ingest_format` (nested-tar 10x mtx handling for GSE151511).
- **Documentation:** `README.md` (results/limits/figure-first structure), this file.

## How I verified it

1. **Golden-data regression tests:** 58 pytest tests pass (`pytest tests/ -v`). These assert deterministic outputs match committed golden fixtures; any code change that alters behavior fails the suite.
2. **Determinism checks:** double-run identical checksums; SVD sign convention removes sign ambiguity; GMM gating is deterministic given the fixed project seed (20200208); donor/study splits are seed-deterministic.
3. **Cross-validation against scikit-learn:** `test_metrics.py` cross-checks macro-F1, per-class recall, and Brier score against `sklearn.metrics` implementations (agreement to 1e-9).
4. **Manifest checksum verification:** `test_manifest.py` confirms SHA-256 locking works (matching file passes, mismatch fails, missing file returns False).
5. **Edge cases:** empty-cell handling (all-zero counts → no NaN), ragged matrix detection, unmapped gene dropout, duplicate Ensembl ID collapsing.

## What I did NOT use AI for (and why)

- **Scientific conclusions:** the headline question (how much protein structure does RNA-only recover?) requires running the actual models on real data. The code scaffolding is complete; the science is not yet done.
- **Model training:** Geneformer fine-tune, scVI/totalVI training, CellTypist classifier fitting — these require GPU/MPS compute and real data. The adapter interfaces are wired; the training loops are TODO.
- **Data acquisition:** I cannot download proprietary or large public datasets. The manifest (`data/manifests/datasets.lock.yaml`) is a template; the user must populate accessions, URLs, and checksums.

## Verification philosophy

The golden-data approach means: if I (or anyone) changes `core.py` and accidentally breaks determinism or correctness, the test suite fails immediately. The fixtures are tiny and synthetic, so CI runs in seconds. This is the standard "characterization test" pattern — snapshot the current correct behavior, then catch regressions.

## Tools used

- **LM Studio Code (this assistant):** scaffolding, module implementation, test writing, documentation.
- **No external code generation tools** (Copilot, Cursor, etc.) were used for this project.