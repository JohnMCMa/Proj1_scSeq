# How I used AI coding tools

## What the assistant wrote

- **Project scaffolding:** directory layout, `.gitignore`, `pyproject.toml`, `environment.yml`, `Dockerfile`, CI workflow (`.github/workflows/ci.yml`).
- **Deterministic core modules:** `src/scseqfm/core.py` (log1p normalize, SVD embedding), `harmonize.py` (gene symbol → Ensembl mapping, shared gene space, marker dropout report), `splits.py` (donor/study leak-free splits), `metrics.py` (macro-F1, rare-type recall, ECE, Brier), `data.py` (dataset manifest + checksum verification).
- **Protein gating:** `src/scseqfm/gating.py` — per-marker 2-component Gaussian mixture (scikit-learn `GaussianMixture`) on log1p-transformed ADT counts → **three-state calls** (positive / negative / no-call-NaN) via a symmetric 90% confidence rule; degenerate-channel fallback; panel-level gating; **mutually exclusive L1 assignment** (`gate_l1_labels`) with preferred-clone encoding (`PREFERRED_CLONES`: CD3-1, CD4-2, CD8, CD56-1, CD19, CD14, CD11c, CD45-2, CD45RA/RO) and isotype negative-mode validation.
- **Seed policy:** `src/scseqfm/config.py` — single project-wide seed (20200208) used as the default for gating, splits, model init, and fixture generation.
- **Model adapter interfaces:** `src/scseqfm/models/__init__.py` — uniform `fit`/`embed`/`predict_proba` interface for scVI/totalVI, Geneformer, scGPT, CellTypist, logistic regression; dependency-gated so the repo imports on a bare machine.
- **scVI/totalVI adapter:** `src/scseqfm/models/vi.py` — `VIAdapter(modality='rna'|'multimodal')` wrapping scvi-tools 1.5.3 SCVI/TOTALVI. Verified against the installed API: `setup_anndata` BEFORE model construction; totalVI expects ADT in `obsm['protein']` (RNA in X); `shuffle_set_split=False` for determinism. Seeds (torch/numpy/lightning) set to the project seed (20200208). Tests gated with `pytest.importorskip("scvi")` so they skip in the 3.9 test venv and run in `.venv-ml` (Python 3.12).
- **Golden test harness:** `tests/` (104 tests), `scripts/make_golden.py` (fixture generator incl. synthetic bimodal gating channels), `tests/golden/` (committed synthetic fixtures), `scripts/make_golden_subset.py` (real-data golden subset generator).
- **Evaluation harness:** `scripts/run_evaluation.py` — runs VIAdapter (rna + multimodal) and GMM gating over the golden real-data subset across 5 seeds (20200208–20200212), donor split 6 train / 2 test, writes `results/eval_subset.json` (gitignored harness output; results transcribed into `docs/WRITUP.md`).
- **Fine-tuning (transfer-learning) plan:** `docs/FINETUNE_PLAN.md` (v1, 2026-12-10) — implementation plan for scVI/totalVI pretrain + fine-tune on the two locked RNA-only corpora (Eryilmaz 354,958 / Indonesia 462,034 cells) and in-Hao totalVI. All scvi-tools 1.5.3 scArches API facts in it (`load_query_data` flags, `_set_params_online_update` freeze semantics, `prepare_query_anndata` zero-pad/sort + 0.8 ratio warning, `save`/`load`, `train` defaults incl. TOTALVI's scheduler defaults, `get_latent_representation`) were verified against the installed source in `.venv-ml`; the corpus gene-overlap table was computed from the SHA-locked files.
- **Label curation maps:** `data/manifests/label_maps/{cellxgene_indonesia_pbmc,cellxgene_eryilmaz_vaccine_pbmc}.yaml` — 100%-coverage `source_label → project_l1` maps (Indonesia keyed on `author_cell_type` 13 classes; Eryilmaz keyed on the authors' 16-class merged `celltypes` column; 1:1 partitions verified by crosstab). The AI proposed the mappings and flagged the four judgment calls (plasma→B, Proliferating T/NK→other, T DN→other T, HSC→other); **the user reviewed the full tables and approved all four on 2026-12-10** — the approved maps are the ones committed.
- **MPS calibration:** `scripts/calibrate_mps.py` — 5,000-cell seeded slices per corpus, timed epochs on MPS, RSS, `train_size=1.0` smoke test, linear extrapolation to the 100-epoch pretrain budget. Findings it delivered: G3 (35–36k-gene) fits cost 3.8× more per cell than the 191-gene headline run (voiding the plan's v1 budget → recalibrated to ≈5.3 h total), and TOTALVI `train(train_size=1.0)` crashes unless `reduce_lr_on_plateau=False` (baked into the recipe + documented in AGENTS/WRITUP).
- **Nextflow pipeline:** `main.nf`, `modules.nf`, `nextflow.config` — 5-stage workflow (ingest → harmonize → embed → evaluate → report) with resource labels and tracing; ingest dispatches on `ingest_format` (nested-tar 10x mtx handling for GSE151511).
- **Documentation:** `README.md` (results/limits/figure-first structure), this file.

## How I verified it

1. **Golden-data regression tests:** 104 pytest tests pass (1 skipped: scvi-gated) in the Python 3.9 test venv (`.venv`), and the scvi-gated test additionally runs in `.venv-ml` (Python 3.12). These assert deterministic outputs match committed golden fixtures; any code change that alters behavior fails the suite.
2. **Determinism checks:** double-run identical checksums; SVD sign convention removes sign ambiguity; GMM gating is deterministic given the fixed project seed (20200208); donor/study splits are seed-deterministic.
3. **Cross-validation against scikit-learn:** `test_metrics.py` cross-checks macro-F1, per-class recall, and Brier score against `sklearn.metrics` implementations (agreement to 1e-9).
4. **Manifest checksum verification:** `test_manifest.py` confirms SHA-256 locking works (matching file passes, mismatch fails, missing file returns False).
5. **Edge cases:** empty-cell handling (all-zero counts → no NaN), ragged matrix detection, unmapped gene dropout, duplicate Ensembl ID collapsing.

## What I did NOT use AI for (and why)

- **Scientific interpretation of results:** the assistant wrote the evaluation harness and ran it, but the scientific conclusions drawn from the numbers (e.g., how much protein structure RNA-only embeddings recover vs. totalVI) are the user's judgment. The harness output is recorded verbatim in `docs/WRITUP.md`.
- **Data acquisition:** I cannot download proprietary or large public datasets. The manifest (`data/manifests/datasets.lock.yaml`) is populated with accessions and checksums, but downloads are run by the user.
- **Final sign-off on cross-study transfer and CAR-T stretch goals:** these remain TODO in `docs/WRITUP.md`; no AI-written results exist for them yet.

## Verification philosophy

The golden-data approach means: if I (or anyone) changes `core.py` and accidentally breaks determinism or correctness, the test suite fails immediately. The fixtures are tiny and synthetic, so CI runs in seconds. This is the standard "characterization test" pattern — snapshot the current correct behavior, then catch regressions.

## Tools used

- **LM Studio Code (this assistant):** scaffolding, module implementation, test writing, documentation.
- **No external code generation tools** (Copilot, Cursor, etc.) were used for this project.