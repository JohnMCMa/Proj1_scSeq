# AGENTS.md — project instructions for agents and contributors

Standing policies for this repository. They are non-negotiable defaults; any
deviation must be an explicit, recorded decision (see `docs/WRITUP.md` for
failure cases and `docs/AI_USAGE.md` for AI-assistance provenance).

## Mission

Evaluate how much protein-defined immune structure RNA-only foundation-model
embeddings recover, compared with totalVI using both modalities. Headline
reference: Hao et al. 2021 multimodal PBMC (GSE164378). See `README.md`
(results/limits/figure first) and `docs/WRITUP.md` (one-page write-up).

## Current state — session checkpoint (2026-12-14)

Rewrite this block **in place** as phases complete (it is the fast path for a
resuming session; the durable record is `docs/FINETUNE_PLAN.md` §11 + `docs/WRITUP.md`).

- **Done (2026-12-14 session): CAR-T stretch driver** —
  `scripts/run_car_t_stretch.py` + `tests/test_car_t_stretch.py` (17 tests;
  the five `data/curated`-dependent ones skip in CI). Per-sample scVI
  (`.venv-ml`) embeddings of the 24 GSE151511 infusion products → KMeans
  cytotoxic/exhausted state annotation (`STATE_PANELS`, argmax posterior +
  abstention floor) → CR-vs-PD association (two-sided Mann–Whitney U + Holm
  step-down) + descriptive histology table; reads the committed sample→response
  mapping, Ensembl gene space (`car_t_ensembl`: overlap/g1/full), harness
  discipline (seed 20200208, crash-safe resumable JSON, `--dry-run`,
  deterministic KMeans). **CI-safety bug found + fixed this session:**
  `car_t_ensembl()` validated its `space` arg *after* reading
  `data/curated/.../ac01.h5ad`, so the ungated rejects-unknown-space test would
  have raised `FileNotFoundError` (not `ValueError`) on the CI runners (no
  `data/curated`, gitignored); fail-fast validation added ahead of any I/O,
  verified by simulating the CI condition (data/curated hidden → 12 passed / 5
  skipped, then restored 32→32 files). scipy needed by `mannwhitney_report` is
  already an implicit dep (the dev extra's scanpy pulls scipy>=1.8). Suites
  green: `.venv` 191 passed/13 skipped; `.venv-ml` 258 passed/9 skipped;
  `.venv-scgpt` 200 passed/4 skipped. **The real 24-sample run remains
  user-gated** (memory separation); pre-flight = `--dry-run` + a CPU smoke.
- **Done & pushed (2026-12-14): CAR-T stretch groundwork** — extracted the
  sample→response mapping from the GEO sample characteristics (fields
  `3mo pet/ct` + `histology`) and committed it as
  `data/manifests/car_t_gse151511_samples.csv` (24 samples; donor = sample is
  1:1; response CR 9 / PD 13 / PR 1 / NE 1; histology DLBCL 16 / tFL 6 /
  PMBCL 2). This resolves the WRITUP failure-case blocker and unblocks
  donor-level splitting for the stretch. Also established: GSE151511 was
  **already downloaded + SHA-locked (2026-12-08) and ingested** into 24
  curated per-patient h5ads (2026-12-09, `data/curated/`) — the "not started"
  status referred to the analysis, not the ingest. Remaining stretch work:
  hg19→GRCh38 harmonization + marker audit, embedding, response association.
- **Done & pushed (origin/main @ `182bf99`, 2026-12-14):** **Geneformer fine-tune
  ladder G0–G3 RUN COMPLETE + transcribed** — the user-launched CPU run
  (~39 min wall, within the ~42-min budget) produced `results/gf_finetune.json`
  (4 rows × 5 seeds; donor_split test side varies by seed — 436/521/548/648
  cells, seed 20200208 draws 3 test donors; all splits sum to 2,001, no slice
  contamination). **G0 reproduces the committed zero-shot row exactly**
  (0.8183/0.7599/0.0559/0.1313 — two independent drivers agree to 4 decimals).
  **G3 (full fine-tune) = 0.8517 ± 0.0339 — the project's best RNA-only
  macro-F1** (scVI 0.827, Geneformer zero-shot 0.818, scGPT 0.749).
  Pre-registered criteria (GF_FINETUNE_SPEC §6): criterion 2 ("fine-tune helps")
  **passes** (+3.3 pts over G0, rare recall 0.784 ≥ 0.70); gap-closure
  **+31.8%** (first positive number in the project); criterion 1 (|G1−G0| ≤
  0.02) **fails by 0.0024 — recorded verbatim** (plausible cause: classifier
  recipe, G0 = sklearn LogReg L2 vs G1 = AdamW head; not a feature-extraction
  failure); criterion 5 tripwire not fired at row means (per-seed note: seed
  20200208 has the highest ECE on every row). WRITUP gains the G0–G3 table +
  verdicts; README/AI_USAGE updated.
- **Done & pushed (origin/main @ `e97763f`, 2026-12-14):** **scGPT zero-shot row (S0)** —
  `src/scseqfm/models/scgpt.py` (frozen `<cls>` 512-d embeddings,
  bit-identical to the official `get_batch_cell_embeddings` path; MPS
  nested-tensor mask op `aten::_nested_tensor_from_mask_left_aligned` is
  unimplemented on MPS and the official path always passes a padding mask →
  **CPU-only row**, `PYTORCH_ENABLE_MPS_FALLBACK=1` is the documented
  workaround), `scripts/run_scgpt_zeroshot.py` (resumable JSON driver),
  `scripts/make_scgpt_symbol_map.py` + `tests/golden/
  scgpt_task_space_symbols.json` (Ensembl→symbol map; scGPT's vocab is
  symbol-keyed, 191/191 task-space coverage — better than Geneformer's
  189/191), `tests/test_scgpt_adapter.py` (runs in `.venv-scgpt`; the
  pure-JSON vocab-coverage part runs in `.venv`), `requirements-scgtxt.txt`
  + `requirements-scgtxt.lock.txt` (**third pinned env** `.venv-scgpt`:
  torch 2.3.1 + scgpt 0.2.4 + torchtext 0.18.0 + numpy 2.5.5 — scgpt needs
  scvi-tools<1.0 and torchtext's C ext needs the torch 2.3.x ABI, so it
  cannot share `.venv-ml`; embeddings are the env boundary, evaluation stays
  in the deterministic core). **S0 row: macro-F1 0.7486 ± 0.0252** (5 seeds,
  CPU, ~5 s/seed) — below Geneformer (0.818) and scVI (0.827) with markedly
  worse calibration (ECE 0.208 vs 0.056/0.033; Brier 0.258 vs 0.131/0.130);
  WRITUP table + "Resolved: scGPT 0.2.4 stack" section updated. Also fixed:
  docstring version refs (scGPT **0.2.4** not 0.4.3, torch **2.3.1** not
  2.15) and the requirements `numpy<2` pin → `numpy==2.5.5` (match the
  verified env). Suites green: `.venv` 174 passed/13 skipped; `.venv-ml`
  241 passed/9 skipped; `.venv-scgpt` 183 passed/4 skipped.
- **Done & pushed (origin/main @ `a563816`, 2026-12-13):** fine-tuning plan v1; P0; P1a
  (`VIAdapter.pretrain/finetune/embed`, `32f99f1`); P1b (`label_maps.py` +
  tests, cross-corpus golden fixtures + `tests/test_cross_subset.py`, the
  `run_transfer.py` row-matrix driver); **totalVI batch-invariance** (assistant
  decision, user-confirmed: `VIAdapter.pretrain` forces `batch_key=None` for
  `modality="multimodal"` so the latent never consumes donor batch codes — the
  scVI-vs-totalVI gap isolates the modality effect) + **transfer-driver
  vocabulary fix** (`MODALITY_OF` maps the driver's "scvi"/"totalvi" row
  vocabulary into the adapter's "rna"/"multimodal" contract at all 5 sites,
  pinned by `tests/test_transfer_driver.py`).
- **Done, pushed (commit `445fbc4`, 2026-12-12):** **evaluate
  label-space fix** (assistant decision, user-approved: `evaluate_classifier`
  encoded test labels in the wrong space — test-only → codes 0..K-1 vs the
  classifier's train columns — crashing `brier_score` and silently misaligning
  F1/rare-recall/ECE; now truth is encoded in `clf.classes` space and test-only
  classes get sentinel code `n_classes` = guaranteed misses, pinned by
  `tests/test_evaluate_classifier.py`) + **R10 strict-reference crash fix**
  (`merged[keep.to_numpy()]` → `merged[keep]`; `np.isin` on a pandas Series
  returns a raw ndarray with no `.to_numpy()`; would have raised `AttributeError`
  ~3 h into the overnight run). Headline 0.827/0.924 unchanged by both.
- **Overnight transfer run COMPLETE + transcribed (P5 done, 2026-12-11):**
  `results/transfer.json` clean (0 anomalies) after `scripts/fix_stale_seeds.py`
  pruned the stale smoke-run seed (a resumable state file keyed only by seed is
  vulnerable to slice-mixed contamination — see WRITUP failure cases). Anchors
  recovered: R0a scVI-from-scratch **0.8244 ± 0.0230**, R0b totalVI-from-scratch
  **0.9264 ± 0.0246** (match the 0.827/0.924 headline). `scripts/transcribe_
  transfer.py` → `docs/TRANSFER_RESULTS.md`; the WRITUP "Cross-study transfer"
  section carries the R0a–R12 row table + the mechanical §11 criteria verdicts.
  Headline mechanical result: **Q1 = "no"** — no scVI golden variant clears the
  +2.0 pt floor over R0a (the §11 pre-registered negative result stands);
  gap-closure −17.2%. Suites green (re-verified 2026-12-11): `.venv` 162
  passed/2 skipped; `.venv-ml` 195 passed.
- **Done, pushed (2026-12-12 session):** the two P5 tools (`scripts/transcribe_transfer.py`,
  `scripts/fix_stale_seeds.py`), `docs/TRANSFER_RESULTS.md`, the
  WRITUP/AI_USAGE/README updates, the `VIAdapter.fit` accelerator fix
  (`accelerator="auto"` → `self.device`; Lightning downgrades "auto" to CPU on
  macOS, so from-scratch rows R0a–R5 logged `device=cpu` while R6+ used MPS —
  an honest mixed-device record, see WRITUP "Resolved: `VIAdapter.fit` passed
  `accelerator=\"auto\"`"), the `modules.nf` harmonize `import sys` fix, and
  the FINETUNE_PLAN §11 / checkpoint phase-status updates. Suites re-verified
  green pre-commit (2026-12-12): `.venv` 162 passed/2 skipped; `.venv-ml`
  195 passed.
- **Execution is user-launched, NOT from the AI coding session** (memory
  separation, user decision 2026-12-11): heavy runs are launched by the user in
  a separate terminal; outputs (`results/*.json`, `models/refs/`) are gitignored.
  The 2026-12-11 overnight MPS run followed this and is complete.
- **Next:** (1) researcher writes the Q1–Q5 narrative — the five questions are
  now listed verbatim in the WRITUP "Cross-study transfer" section (`57f1318`);
  the narrative placeholder remains for the researcher's judgment. Repo-audit
  items resolved 2026-12-12 (documented, not code-fixed): main.nf/modules.nf
  are spec-driven skeletons (inline processes are TODO stubs;
  `data/reference/gene_mapping.tsv` is a stale reference) — the real execution
  path is `scripts/run_evaluation.py` + `scripts/run_transfer.py`; ci.yml is
  correct as-is (the empty `ml` extra is intentional: scvi-tools requires
  Python ≥3.12, CI runs 3.9/3.11). All committed work pushed to origin
  (2026-12-12, user decision). (2) ~~Geneformer embedding row~~ **Done
  2026-12-13** (zero-shot row run + committed; 0.818 ± 0.038 in WRITUP);
  ~~the user-launched G0–G3 ladder run~~ **Done 2026-12-13** (transcribed
  this session; G3 = 0.852 — the project's best RNA-only number; criterion-1
  narrow fail recorded verbatim); scGPT zero-shot done 2026-12-14. Remaining
  foundation-model work: none pending — the researcher may still chase the G1
  head recipe (criterion-1 fail, 0.0024 over) if desired. (3) CAR-T stretch —
  **mapping done 2026-12-14** (`data/manifests/car_t_gse151511_samples.csv`;
  ingest already complete since 2026-12-09); **driver done 2026-12-14**
  (`scripts/run_car_t_stretch.py`: per-sample scVI embedding → KMeans state
  annotation → CR-vs-PD MWU/Holm association; see the top bullet). Remaining:
  the user-gated 24-sample run + the hg19→GRCh38 gene-space audit (the driver
  resolves the space by Ensembl ID, which is build-independent; the coordinate
  liftover question is the researcher's).
- **Done (2026-12-12, assistant session):** WRITUP Citation section completed —
  all 8 citations verified against Crossref/Europe PMC/NCBI eutils (Hao 2021
  *Cell* 184(13):3573-3587.e29; Eryilmaz 2026 *JCI Insight* 11(4); Fachrul 2026
  bioRxiv 10.64898/2026.02.15.704933; Deng 2020 *Nat Med* 26(12):1878-1887 =
  the GSE151511 CAR-T paper, PMID 33020644; scvi-tools = Gayoso 2022 *Nat
  Biotechnol* 40(2):163-166; Geneformer = Theodoris 2023 *Nature*
  618(7965):616-624; scGPT = Cui 2024 *Nat Methods* 21(8):1470-1480; CellTypist
  = Domínguez Conde 2022 *Science* 376(6594):eabl5197). WRITUP "Open" failure
  cases status-tagged (two items addressed by standing policy). Remaining
  researcher-owned work: the Q1–Q5 narrative; the CAR-T stretch (GSE151511
  ingest + donor/response mapping); foundation-model rows (Geneformer/scGPT) if
  ever run.
- **Done (2026-12-13, assistant session): Geneformer V2-104M tokenizer port**
  — `src/scseqfm/tokenize.py` (deterministic rank-encoding port; **bit-identical
  to the official `tokenize_anndata`** on the committed fixture, stable across
  numpy 2.0.2/2.5.5), `scripts/make_gf_golden.py`, `tests/test_tokenize.py`
  (8 tests, no heavy deps — runs in the 3.9 CI venv),
  `tests/golden/geneformer_tokenization_{input,expected}.npz`,
  `data/manifests/reference.lock.yaml` (official pickle SHA-256s; the pickles
  themselves stay gitignored under `data/raw/`). Official-source audit findings
  (WRITUP §"Geneformer V2-104M tokenizer"): not pip-installable (eager pickle
  load at import), pandas ≥2 positional-indexing incompatibility, upstream
  empty-cell + `custom_attr_name_dict=None` crash, `tokenize_anndata` ignores
  `special_token`/`model_input_size` (raw tokens; CLS/EOS live in
  `create_dataset`), set-based "injective" branch does NOT sum duplicate
  Ensembl IDs. 189/191 RNA genes of the Hao golden subset are in the V2
  vocabulary (2 out: ENSG00000211898/99). Suites green: `.venv` 170
  passed/2 skipped; `.venv-ml` 203 passed.
- **Done (2026-12-13, assistant session): Geneformer V2-104M zero-shot
  embedding row** — `src/scseqfm/models/geneformer.py`
  (`GeneformerAdapter`: frozen BERT via transformers, eval mode, **no
  training**, mean-pooled last-layer latent, deterministic on CPU; 1:1
  alignment guard raises if official tokenization drops empty cells instead
  of silently shifting harness rows; `vocab_coverage`; lazy
  torch/transformers imports + `DependencyMissing` — same gating pattern as
  `models/vi.py`), harness row + `--device` flag in
  `scripts/run_evaluation.py`, `tests/test_geneformer_adapter.py` (17 tests,
  transformers+torch-gated → run in `.venv-ml`, skip in `.venv`). 5-seed CPU
  run: **0.8183 ± 0.0377** macro-F1 (rare 0.760 ± 0.084, ECE 0.056 ±
  0.011, Brier 0.131 ± 0.021, ~7 s/seed) — recorded verbatim in WRITUP;
  the narrative is the researcher's. **Repo-hygiene fixes:** `.gitignore`
  `models/` → `/models/` (the unanchored rule was silently hiding everything
  under `src/scseqfm/models/`), `.venv-ml/` added + the 39 leaked venv files
  untracked (`git rm -r --cached`; working tree untouched). Suites green:
  `.venv` 170 passed/3 skipped; `.venv-ml` 220 passed.
- **Done (2026-12-13, assistant session): Geneformer fine-tune ladder (G1–G3)
  — implemented + test-pinned, execution user-gated** —
  `src/scseqfm/models/geneformer.py` gains `finetune()` (the freeze ladder:
  "head" = frozen eval-mode backbone + cached frozen features + trained linear
  head; "partial" = last `n_layers` transformer layers + head; "full" =
  everything; shared recipe AdamW / weight_decay=0.01 / epochs=10 /
  batch_size=32, per-epoch seeded shuffle via `torch.Generator`) and
  `predict_proba()` (columns = sorted training labels, exposed as
  `finetune_classes`; RuntimeError before finetune); the `fine_tune=True`
  NotImplementedError stub is removed. New `scripts/run_gf_finetune.py` driver
  (G0–G3 × 5 seeds, crash-safe resumable JSON, `--dry-run` verified,
  slice-contamination guard reusing the transfer-driver lesson) +
  `tests/test_geneformer_finetune.py` (15 tests, transformers+torch-gated →
  `.venv-ml`) + `docs/GF_FINETUNE_SPEC.md` (row matrix, freeze ladder,
  determinism protocol, pre-registered criteria; budget table pending
  calibration). **Two test-spec bugs found + fixed:** (1) the softmax row-sum
  assertion used `atol=1e-9` — unachievable for a float32 pipeline (eps
  1.19e-7); relaxed to `atol=1e-6`; (2) "full moves every named parameter"
  is false — the V2-104M checkpoint ships **no pooler weights** and the
  pooler is not in the loss's computation graph (grad=None → AdamW skips), so
  the unmoved set is exactly `{pooler.dense.weight, pooler.dense.bias}`; the
  test now pins that contract. Both documented in WRITUP §"Failure cases".
  Suites green: `.venv` 170 passed/4 skipped; `.venv-ml` 235 passed.
  **Next: calibration + the user-launched G0–G3 run** (compute decision;
  spec §8 runbook).
- **Do not re-derive:** F1 ≡ F0 (plan §4.2/Appendix A; the harness records the
  real-data max diff per R2/R8); scvi-tools 1.5.3 transfer-API semantics
  (`vi.py` docstring + `tests/test_models_vi_transfer.py`); **totalVI is
  batch-invariant (assistant decision 2026-12-11, user-confirmed; WRITUP
  §"Decision: totalVI is batch-invariant")** — the adapter drops `batch_key`
  for multimodal, so the
  scVI-vs-totalVI gap isolates the modality effect (RNA vs RNA+ADT); the
  Balanced config (plan §7.1 final-run note; recorded in
  `results/transfer.json config`); the
  R6/R7 zero-shot rows intentionally zero-pad ~15.4–15.8 k G3 genes
  (ratio_of_reference ≈ 56% — plan §6 documents this; the <80% warning is
  expected, not a failure); G1 = the 191 RNA genes of `tests/golden/
  hao_subset_ci.h5ad` (the committed artifact that defines the task space);
  the V2-104M checkpoint ships **no pooler weights** and unused parameters
  never move under finetune (grad=None → AdamW skips — the "full" variant
  moves 197/199; pinned by `test_geneformer_finetune.py`, WRITUP §"Failure
  cases"); float32 softmax row sums need `atol=1e-6`, never 1e-9 (same WRITUP
  section; precision-appropriate tolerances, AGENTS §2).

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
  hg19-based; sample→donor mapping and response labels come from GEO
  sample characteristics (not in the matrix files) — **extracted + committed
  2026-12-14**: `data/manifests/car_t_gse151511_samples.csv` (donor = sample
  1:1; `3mo pet/ct` response CR 9 / PD 13 / PR 1 / NE 1; histology DLBCL 16 /
  tFL 6 / PMBCL 2; paper Deng 2020 *Nat Med*, PMID 33020644). The 24 curated
  per-patient h5ads were ingested 2026-12-09 (`data/curated/`, gitignored).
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
pytest tests/ -q                                  # full suite (170 in .venv py3.9; 220 in .venv-ml py3.12)
./.venv/bin/python scripts/make_golden.py          # regenerate synthetic fixtures (intentional spec changes only)
./.venv/bin/python scripts/make_golden_subset.py   # regenerate the real-data golden subset (needs data/curated)
./.venv/bin/python scripts/lock_dataset.py --dataset <name> --path <file>   # lock a downloaded dataset
./.venv-ml/bin/python scripts/run_evaluation.py --seeds 5          # headline evaluation (scVI/totalVI/Geneformer/GMM rows; CPU by default)
./.venv-ml/bin/python scripts/run_transfer.py --rows all --seeds 5 --device mps  # transfer matrix (~4 h; resumable; COMPLETE — see AGENTS "Current state")
nextflow run main.nf -resume                       # full pipeline
```

## Repository map

```
src/scseqfm/        core.py harmonize.py splits.py metrics.py gating.py data.py config.py tokenize.py models/ (vi.py, geneformer.py)
tests/              pytest suite; tests/golden/ = committed regression fixtures
scripts/            make_golden.py, lock_dataset.py, run_evaluation.py, run_transfer.py
main.nf modules.nf  Nextflow pipeline (ingest → harmonize → embed → evaluate → report)
data/manifests/     datasets.lock.yaml — reproducibility source of truth (committed)
data/raw/            downloaded datasets (gitignored)
docs/               AI_USAGE.md, DATA.md, WRITUP.md, FINETUNE_PLAN.md, TRANSFER_RESULTS.md
.github/workflows/  ci.yml — pytest matrix on every push
```
