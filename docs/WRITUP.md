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

Headline numbers below; the full evaluation protocol (seeds, splits, runtimes) is documented in each results section.

### First real results (2026-12-09): golden subset, donor-held-out — FINAL 5-seed mean ± std

Real-data golden subset (`tests/golden/hao_subset_ci.h5ad`, 2,001 cells, 8
donors), 5-seed mean ± std from `scripts/run_evaluation.py --seeds 5` (seeds
20200208–20200212; `donor_split(test_fraction=0.2)` → 6 train / 2 test donors
per seed, 1,565 train / 436 test cells; scVI/totalVI trained in `.venv-ml`,
torch 2.15.0 / scvi-tools 1.5.3, MPS with fallback).

| Model | Modality | Macro-F1 | Rare-type recall | ECE | Brier | Runtime |
|-------|----------|----------|------------------|-----|-------|---------|
| scVI latent + LogReg | RNA | **0.827 ± 0.023** | 0.769 ± 0.057 | 0.033 ± 0.006 | 0.130 ± 0.018 | 25s |
| totalVI latent + LogReg | RNA+ADT | **0.924 ± 0.027** | 0.887 ± 0.047 | 0.035 ± 0.005 | 0.054 ± 0.015 | 85s |
| GMM gating (L1) | ADT | 0.457 ± 0.000 | 0.000 ± 0.000 | — | — | <1s |

**Headline finding (final):** RNA-only scVI embeddings recover 82.7% macro-F1
of the protein-defined structure; totalVI (both modalities) recovers 92.4% —
a +9.7-point gain from adding protein, with rare-type recall +11.8 points
(0.769 → 0.887). Both far exceed marker-positive GMM gating (0.457), which
collapses on exclusion-defined classes (DC/other). The seed spread is modest
(σ ≤ 0.06 on F1), so the totalVI > scVI gap is stable across model-init seeds.
Calibration tracks accuracy: ECE stays small for both models (0.033–0.035),
and totalVI's Brier is ~2.4× lower — the ADT channel sharpens posterior mass.
The gating row scores "unassigned" as misses (rare_type_recall 0.0) per the
abstention-as-error convention; gating is not donor-split-limited in the
harness, hence its larger n_test (2,001 vs 436).

### Cross-study transfer — locked datasets

Two RNA-only collections locked (SHA-256 verified against `data/raw/`):

- **Eryilmaz et al. 2026 vaccine PBMC** — CELLxGENE
  `5912a204-1095-4ea1-9ab1-362a638fe5a2` (JCI Insight
  doi:10.1172/jci.insight.199245). 354,958 cells × 35,476 genes,
  Ensembl-keyed, RNA-only (no ADT channels hosted, despite the paper's
  DOGMA-Seq surface protein + Cell Hashing). 15 profiled donors of 31
  enrolled. **The API's `suspension_type: nucleus` is a curation error** —
  the data is whole-cell PBMCs; verified empirically via
  `scripts/verify_suspension.py` (MT fraction 2.2%, mt-rRNA absent →
  non-3' chemistry) and confirmed by the paper's whole-cell isolation.
- **Fachrul et al. Indonesia cohort** — CELLxGENE
  `cellxgene_indonesia_pbmc` (file `6a322de5-…`, 3.86 GB). 199
  unrelated Indonesians (Bali + New Guinea), 10x 5' v2, GRCh38, schema
  7.1.0, whole cells, Ensembl-keyed (36,030 genes), raw counts in `raw.X`.
  `donor_id` is per-individual (283–5,277 cells/donor, median 2,339);
  the DPS/PDW/SER/YOB prefixes are site/region groups, not donor pooling.
  13 cell types. The separate Myeloid (`b3875c91`) and Lymphocyte
  (`55ec1734`) datasets are filtered views of the same donors, NOT
  independent studies — do not treat them as extra cohorts.

**Transfer protocol.** (1) Gene-space harmonization: both are Ensembl-keyed,
so the shared-gene intersection is computed directly against the Hao
baseline with no symbol conversion. The 5'-vs-3' chemistry gap (Indonesia
5' v2 vs Hao 3') is a real but manageable confound — gene-space overlap and
marker-dropout audit gate inclusion. (2) Label transfer: CELLxGENE
`celltype.l1`-style dotted labels mapped to the project's l1/l2 vocabulary
by manual curation, not string matching. (3) Splits: donor-grouped within
each dataset; leave-one-study-out between datasets (no batch leakage).
(4) Evaluation: identical metrics as the headline (macro-F1, rare-type
recall, ECE, Brier, 5 seeds × donor split) so transfer performance is
directly comparable to the +9.7-point protein-gain result.

**Implementation plan: `docs/FINETUNE_PLAN.md`** (v1, 2026-12-10; calibration
done) — corpora and gene-space design (191-gene task space / Hao-full /
corpus-full), the freeze ladder (frozen probe → partial → full fine-tune),
scvi-tools 1.5.3 `load_query_data` semantics (verified against installed source),
the determinism protocol, the MPS compute budget (~5.3 h total, calibrated on
2026-12-10), the full row matrix (R0–R12), the `VIAdapter` `pretrain`/`finetune`
extension spec, and pre-registered success criteria. Not yet executed: no
fine-tuning results exist yet.

### CAR-T stretch

> **TODO:** relate embedding-derived cell states (e.g., cytotoxic vs exhausted clusters) to clinical response labels.

## Failure cases

### Resolved (2026-12-11): `evaluate_classifier` encoded test labels in the wrong space — silent metric corruption + crash

`scripts/run_evaluation.py::evaluate_classifier` encoded the **test** label
vector in isolation (`_encode_labels` → dense codes 0..K-1, K = unique test
classes) while the predicted-probability columns live in the **train** class
space (`clf.classes`). The two code spaces only coincide when the test label
set equals the train label set. A small donor-split test set routinely violates
that (a cell type absent from every train donor has no output column), so the
mismatch fired on the first transfer row:

- `brier_score`'s dense-encoding guard raised
  `ValueError: truth codes must be 0..n_classes-1` and killed the driver
  mid-row-matrix (the smoke run died on R0a, the first fine-tune row); and
- `macro_f1` / `rare_type_recall` / `expected_calibration_error` compared
  misaligned code spaces, which would have emitted **silently wrong** numbers
  had the Brier guard not crashed first.

**Fix (decision 2026-12-11):** `evaluate_classifier` now takes `classes`
(the classifier's sorted training-label list) and encodes truth in that space.
Test-only labels — a cell type the model structurally cannot predict — receive
the sentinel code `n_classes` and are counted as **guaranteed misses** in every
metric (F1=0, rare-recall 0, ECE misclassified, Brier p_correct=0 → worst
case). This is the project's abstention-as-error convention (AGENTS.md §0)
applied to evaluation: an unrepresentable class is a miss, never silently
dropped. `brier_score` no longer raises on out-of-range truth codes (they are
misses by definition). Pinned by `tests/test_evaluate_classifier.py` (4 tests)
and the updated `tests/test_metrics.py` brier tests. The headline 0.827 / 0.924
numbers are **unchanged** (the golden-subset test label set equals the train set,
so the legacy path already aligned there); the fix only affects the transfer
driver's small donor-split test sets.

### Resolved (2026-12-11): R10 strict-reference builder crashed on `ndarray.to_numpy()`

`scripts/run_transfer.py`'s R10 row (totalVI, per-seed **strict** reference:
retrain totalVI on the training donors only, then `load_query_data` the golden
query) built the training-donor subset with `merged[keep.to_numpy()]`. But
`keep = ~np.isin(merged.obs["donor_id"].astype(str), test_donors)` — and
`np.isin` on a pandas Series returns a raw **numpy bool array**, which has no
`.to_numpy()` method. The row therefore raised `AttributeError` the moment it
ran. This was a **latent crash no test caught**: the user's `--rows all` smoke
had stopped before R10 (the first strict-reference row), and no unit test
exercises that path with real data. It would have killed the overnight run at
R10 — roughly two-thirds of the way through (~3 h in).

**Fix:** index with the boolean mask directly — `merged[keep]` (anndata accepts
a raw ndarray bool mask for row indexing; verified `(2, 3)` on a toy AnnData).
After the fix the **full 14-row matrix validated end-to-end** via `--dry-run`:
all seven inputs present with correct shapes, G1 rows at 100% overlap, R6/R7 at
the documented ~56% ref-overlap + ~15.4–15.8k zero-pad, R11/R12 cross-transfer
overlaps correct — "dry run OK — safe to launch the real run." Both suites
re-green: `.venv` 162 passed/2 skipped, `.venv-ml` 195 passed. Lesson: a
resumable driver that has never reached a row is not a validated row; validate
the whole matrix with `--dry-run` before launching the real run.

### Open (genuine, not yet resolved)

> - Geneformer tokenization requires rank-encoded inputs; raw counts must be converted before embedding.
> - hg19 → GRCh38 harmonization dropped N genes; key markers [list] survived / were lost.
> - totalVI training on Mac MPS is slow; consider CPU or cloud GPU for full training.
> - Rare-cell-type recall is sensitive to split seed; report mean ± std over 5 seeds.
> - **Gated labels are model-derived, not ground truth.** Mixture-model gates misclassify cells in the component overlap region (posterior ≈ 0.5); a whole rare population can be mislabeled if its mixture component is small. Mitigation: report metrics against both the paper's l1/l2 labels and the derived gated labels; run the threshold-sensitivity check (`tests/test_gating.py::test_threshold_sensitivity`).
> - **GSE151511 sample→donor mapping is not in the matrix files.** The tarball gives one directory per sample (GSM…_acNN); donor grouping and response labels must be joined from GEO sample characteristics. Until that mapping exists, donor-level splitting on the CAR-T data is sample-level only.

## Resolved: TOTALVI `train(train_size=1.0)` silently requires a validation loader

P0 calibration (`scripts/calibrate_mps.py`, 2026-12-10) found that
`TOTALVI.train(..., train_size=1.0, validation_size=0.0)` raises
`"An invalid dataloader was returned from DataSplitter.val_dataloader(). Found
None."` — because `reduce_lr_on_plateau` defaults to **True** for TOTALVI and its
scheduler hooks the validation step. scVI has no such parameters, so the same
recipe trains fine. Fix (baked into the fine-tune plan §4.1 recipe): every
`train()` call sets `reduce_lr_on_plateau=False` (and `early_stopping=False`),
after which `train_size=1.0` works for both model classes. The default-totalVI
scheduler pair would also have broken 5-seed comparability — caught before the
overnight run.

## Resolved: scvi-tools 1.5.3 transfer-API gotchas (P1, 2026-12-10)

Verified against the installed source + CPU-tiny runs while building
`VIAdapter.pretrain/finetune/embed` (all pinned in
`tests/test_models_vi_transfer.py`):

- **`load_query_data` leaves the model "untrained":** it sets
  `is_trained_ = False`, on which `get_latent_representation` raises
  `RuntimeError: Trying to query inferred values from an untrained model` —
  this silently blocks the **f0 frozen probe** (load-only, no `train()`).
  The adapter sets the public `model.is_trained = True` after loading (the
  loaded weights ARE the trained reference's).
- **`train()` is asymmetric:** the generic (SCVI) `train()` has **no `lr`
  parameter** in 1.5.3 — the learning rate belongs to the `TrainingPlan` and
  must go via `plan_kwargs={"lr": ...}` (passing `lr=` leaks into Lightning's
  `Trainer` and raises `TypeError`). `TOTALVI.train` keeps an explicit
  `lr=4e-3` parameter. The adapter routes per class; both record the effective
  lr in the sidecar.
- **F1 (scArches partial) cannot move the z latent: F1 ≡ F0.** With the
  default freeze flags, 1.5.3's `_set_params_online_update` puts
  gradient-zeroing hooks on **every** linear layer of each `FCLayers` block
  (the 1.5.3 VAE nests them as `z_encoder.encoder` / `l_encoder.encoder`, so
  the `"fc_layers" in key` rules match); BatchNorm freezes (`momentum=0`),
  dropout → p=0. The only things that update are `l_encoder` (library size)
  and — totalVI — the protein background; neither enters the z path. Verified:
  max |z(f1) − z(f0)| = **0.0** after fine-tuning. F1 is therefore the
  *procedural control* row of the ladder; F1b (encoder BN running stats
  adapt, ~1e-4 latent shift) and F2 (fully unfrozen, ~1e-2 at 2 epochs tiny)
  do move it. (With `batch_representation="one-hot"` — the default — no
  learnable batch embedding exists in the module at all.)
- **Inference mode:** `get_latent_representation` never calls `module.eval()`,
  but both `fit()` (Lightning) and `load_query_data` (explicit
  `module.eval()`) leave the module in **eval mode** — the adapter re-asserts
  `.eval()` before every extraction as a version-proof guarantee. A
  train-mode forward would shift latents (measured ~1.35 max) and drift
  BatchNorm running stats.
- **Protein channels are validated, not reconciled:** `prepare_query_anndata`
  pads/sorts the RNA var only (never the protein obsm); `load_query_data`'s
  setup re-run raises on a protein column-count or column-name mismatch. The
  query must present the reference's exact channel set.

## Decision: totalVI is batch-invariant (assistant decision 2026-12-11; user re-examined and confirmed retention same day)

**Attribution.** This decision was made by the AI assistant, not the user. On
2026-12-11 the user re-examined it and chose to retain it after the mechanism
below was re-verified empirically against the installed scvi-tools 1.5.3.

**Decision: totalVI (the `multimodal` modality) carries no batch component.**
`VIAdapter.pretrain` ignores `batch_key` for `modality="multimodal"`, so
totalVI's latent never consumes donor batch codes — matching scVI, whose
`encode_covariates=False` already makes its latent batch-invariant. The
scVI-vs-totalVI gap therefore isolates the **modality effect** (RNA vs
RNA+ADT) rather than confounding it with batch handling.

**Why.** Two forces converged:

1. **The one-hot `num_classes` wall (empirically verified 2026-12-11).**
   With `batch_key="donor_id"`, embedding a query whose donor categories the
   reference never saw fails in two layers: first `ValueError: Category <X> not
   found in source registry` (validation layer — cleared by the adapter's
   `_extend_source_categories`), then `RuntimeError: Class values must be
   smaller than num_classes` (encoding layer — the batch field's categorical
   encoding is bounded by the reference's category count, and unseen-donor codes
   fall outside it). The transfer harness embeds **held-out test donors the
   reference never saw**, so for totalVI the `batch_key` path cannot work at
   all. scVI does *not* raise in the same scenario (pinned by
   `test_z_is_batch_invariant`, which embeds an unseen category through the
   extension) — an asymmetry between the two model classes in scvi-tools 1.5.3
   whose internal cause is not diagnosed here; the empirical fact is what
   motivates the asymmetric handling. The module itself contains no batch layer
   in either configuration (verified: no module with "batch" in its name) — the
   wall lives in the encoding path, not in the network.
2. **Donor batch correction is unavailable for the test donors anyway.** The
   reference never saw the held-out donors, so there are no learned per-donor
   parameters to apply to them — a per-donor correction could not transfer. The
   batch field would be inert for exactly the cells the harness cares about.

**Scientific neutrality.** Because the encoder never consumes batch codes
(`encode_covariates=False`; no batch layer exists in the module), batch
handling cannot shift the latent: with `batch_key=None`, z is byte-identical
under any donor relabel (pinned by `test_totalvi_z_is_batch_invariant`). The
change therefore alters no metric — its only effects are making held-out test
donor embedding possible for totalVI and recording `batch_key=None` in the
sidecar.

**Enforcement.** `src/scseqfm/models/vi.py` `VIAdapter.pretrain` forces
`batch_key = None` when `self.modality == "multimodal"` (the scVI/`rna` path is
unchanged — it keeps `batch_key`, a validation-layer no-op for the latent that
exercises the registry-extension the transfer tests pin). Pinned by
`tests/test_models_vi_transfer.py::test_totalvi_z_is_batch_invariant` (z is
byte-identical under any donor relabel) and
`test_totalvi_embed_held_out_test_donors`. The driver
(`scripts/run_transfer.py`) still passes `batch_key="donor_id"` uniformly; the
adapter drops it for totalVI, and the sidecar records the effective
`batch_key=None`.

**Scope note.** This does **not** change the headline Hao result (totalVI
0.924 macro-F1, 2026-12-09): that was a within-corpus donor-split where the
train/test donors are all in the reference, and scVI/totalVI latents were
batch-invariant there too. It matters for the **cross-study transfer rows**
(R0–R12), where the query donors are unseen by the reference.

## Seed policy

All random seeds in this project are set to **20200208** (single constant: `scseqfm.config.SEED`). This covers GMM gating (`random_state`), donor/study split shuffling, model initialisation, and fixture generation. Tests that vary the seed to probe seed-sensitivity pass it explicitly.

## Resolved: CELLxGENE suspension_type metadata error (Eryilmaz 2026 PBMC collection)

The CELLxGENE API reports `suspension_type: nucleus` for collection
`5912a204-1095-4ea1-9ab1-362a638fe5a2` (Eryilmaz et al., JCI Insight 2026,
doi:10.1172/jci.insight.199245). **The paper is correct: the data is
whole-cell.** Evidence:

1. **Paper methods**: "isolated PBMCs were used for genomic profiling";
   "high-quality cells"; DOGMA-Seq measures **surface protein** (CD335, CD19,
   CD4, CD8 used for annotation); **Cell Hashing (HTO)** multiplexing. Surface
   epitopes require an intact plasma membrane — isolated nuclei cannot be
   epitope-stained. This is physically decisive.
2. **Empirical (scripts/verify_suspension.py)**: MT fraction median 2.2% —
   ambiguous against 3' whole-cell references (5–20%) *because* the file's
   chemistry does not capture mt-rRNA (MT-RNR1/MT-RNR2 absent from var; DOGMA-Seq
   is not standard 3' poly-A selection). The 2.2% is mt-mRNA only and is
   consistent with whole-cell under this chemistry. The hosted file is RNA-only
   (no ADT channels), so the surface-protein signal is not checkable in-file.
3. **Likely curation cause**: the curator mapped `assay: 10x multiome` →
   "nucleus" by association (Multiome is commonly nuclei for solid tissues);
   this is a blood/PBMC prep using whole cells.

**Action**: treat `suspension_type` for this collection as whole-cell in all
analysis; the CELLxGENE field is wrong. If we ever rely on the hosted file's
MT fraction for QC, remember it is not comparable to 3' references (mt-rRNA
absent). Consider reporting the metadata error to CELLxGENE curation.

## Gating scheme (project decisions, finalized)

- **Symmetric 90% confidence rule**: a cell is called +/- only when the GMM
  posterior of the higher-mean component is >= 0.9 (positive) or <= 0.1
  (negative); otherwise it is **no-call (NaN)**. No-call cells are dropped from
  L1 assignment (not guessed). `POSTERIOR_THRESHOLD = 0.9` in `config.py`.
- **Mutually exclusive L1 gates**: each cell maps to at most one category
  (CD4 T, CD8 T, NK, B, Mono, DC, other T) or "unassigned". A cell matching
  two categories is a contradiction → unassigned (counted in the report).
- **Preferred clones (BioLegend)**: CD3-1 (T), CD4-2 (CD4), CD8 (CD8),
  CD56-1 (NK), CD19 (B), CD14 (Mono), CD11c (DC), CD45-2 (pan-leukocyte),
  CD45RA/CD45RO (naive/memory). Redundant clones (CD3-2, CD4-1, CD8a, CD56-2,
  CD45-1) are ignored and logged. Encoded in `PREFERRED_CLONES`.
- **NK = CD3−CD56+** (classical definition), not CD3+CD56+.
- **Monocyte = CD14+** (the earlier "CD56+" was a typo).
- **CD45-2** is the pan-leukocyte (lymphocyte/non-lymphocyte lineage) channel;
  **naive/memory uses CD45RA/CD45RO** (isoform-specific), not CD45-2.
- **Isotype controls** (Rat-IgG1-1, Rat-IgG1-2, Rat-IgG2b, Rag-IgG2c) gate
  through the same pipeline and **validate the GMM negative mode** (the negative
  component's mean should sit at the isotype level). A channel whose negative
  mode is far below the isotype level indicates a failed GMM fit (flagged).

## Golden real-data subset (Hao et al.): selection policy + observed gating behaviour

`scripts/make_golden_subset.py` selects ~2,000 cells from the curated Hao
multimodal object, stratified by the **author's** `celltype.l1` × `donor_id`
(NOT by our gating — that would be circular), rare classes oversampled to a
floor of 200, seed 20200208. Outputs: committed CI fixture
(`tests/golden/hao_subset_ci.h5ad`, 4.3 MB: 228 ADT channels + the 191
antibody-target RNA genes), local-only full-gene subset
(`data/curated/hao_subset_full.h5ad`, 41.5 MB), and a committed selection
record (`tests/golden/hao_subset_selection.csv`).

Observed on the subset (2026-12-09), our L1 gating vs the author's l1 labels.
The headline number depends on how abstention (no-call / contradiction →
"unassigned") is scored — both are reported:

| Scoring | Macro-F1 | Meaning |
|---|---|---|
| **All cells** (abstention = wrong) | **0.457** | conservative; treats every refused call as a miss |
| **Called-only** (abstention excluded) | **0.633** | agreement when the gate commits |

Per-class recall **when called**: B 1.0, CD4 T 1.0, NK 1.0, Mono 0.994,
CD8 T 0.993 — near-perfect for marker-positive classes. **DC 0.077, other T
0.091, other 0.0** — the exclusion-defined classes collapse. The abstention
rate per author class explains why: DC 87%, other 85%, other T 78% abstain
(their defining markers are no-call/contradictory for them), vs B 8.4%, CD4 T
12.4%. So the 0.457 is **dominated by abstention on exclusion-defined classes,
not by gating errors on classes the gate can call.** When the gate commits on a
marker-positive class, recall is ~1.0.

This is a known limitation of marker-positive gating for exclusion-defined
classes (DC/other are defined by *absence* of lineage markers, so a no-call on
a lineage marker makes them unassignable), not a bug. It is the first empirical
evidence for the headline question (RNA-only structure recovery is imperfect).
The CI floor (`MACRO_F1_FLOOR = 0.40`) is set against the conservative
(all-cells) number and catches gross regressions only.

Also observed: 2-component GMM no-call rates vary wildly by channel —
CD45-2 (pan-leukocyte, dominant mode) 94% no-call, CD56-1 80%, vs CD19 0.3%.
A 2-component GMM cannot split a channel whose negative mode is tiny; high
no-call on dominant-mode channels is expected behaviour of the symmetric 90%
rule, not a fitting failure.

## Resolved: ingest keep-list silently dropped the paper's labels

The first ingest of the Hao CELLxGENE h5ad filtered obs through a hardcoded
keep-list using **underscore** names (`celltype_l1`), but the file's actual
columns use **dots** (`celltype.l1/l2/l3`) — so the paper's l1/l2/l3 labels
were silently dropped from the curated object. Lesson: ingest keeps ALL obs
columns (obs is small relative to X; filtering risks silent label loss). The
labels were never absent from the source — only from our filtered copy. The GEO
metadata CSV is therefore NOT needed for labels (it remains available as a
cross-check).

## Resolved: antibody panel naming mismatch (XLSX vs GEO features file)

The GSE164378 antibody panel exists in two sources with **different name
conventions**: the GEO supplementary XLSX (`GSE164378_Antibody_HTO_info.xlsx`,
sheet "228 antibody panel (3')") uses **underscores** (`CD3_1`, `CD4_2`,
`CD56_1`, `CD45_2`), while the GEO ADT features file (GSM5008738) uses
**hyphens** (`CD3-1`, `CD4-2`, `CD56-1`, `CD45-2`). Same 228 antibodies,
different separator. Any cross-reference between the panel definition and the
ADT matrix must normalize the separator (hyphen ↔ underscore) or lookups
silently miss. `scripts/parse_antibody_panel.py` normalizes to a canonical
form and emits `tests/golden/antibody_panel_228.json`; `tests/test_antibody_panel.py`
validates that every `PREFERRED_CLONES` entry resolves against the authoritative
panel under normalization. All 10 preferred clones (CD3-1, CD4-2, CD8, CD56-1,
CD19, CD14, CD11c, CD45-2, CD45RA, CD45RO) resolve; no normalized-name
collisions across the 228 entries. CD45RA/CD45RO correctly share one Ensembl
ID (PTPRC/CD45, ENSG00000081237) — they are isoforms, not distinct genes.

## Resolved: byte-exact float checksums are not cross-platform stable

CI caught that golden tests asserting exact SHA-256 checksums of float64 arrays
fail across platforms: `np.linalg.svd` differs in the last ULP across LAPACK/
BLAS backends (Apple Accelerate on macOS vs OpenBLAS on Linux). Golden float
comparisons now use `assert_allclose(atol=1e-8)` against committed `.npy`
fixtures; tests write to `tmp_path` and never mutate fixtures in place. Never
reintroduce exact-byte float assertions (see AGENTS.md policy 2).

## Reproducibility

- All code: this repo (MIT license).
- Data: see `data/manifests/datasets.lock.yaml` for accessions, URLs, and SHA-256 checksums.
- Environment: `environment.yml` (conda) or `Dockerfile`.
- CI: GitHub Actions runs golden-data pytest suite on every push.
- AI assistance: see `docs/AI_USAGE.md`.

## Citation

> **TODO:** cite Hao et al. 2021, Geneformer, scGPT, CellTypist, totalVI as appropriate.