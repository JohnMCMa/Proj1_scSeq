# Fine-tuning (transfer-learning) plan — scVI & totalVI baselines

**Status:** phases 0–4 DONE (2026-12-11); P5 mechanically DONE 2026-12-11 — the full
14-row matrix is transcribed (`docs/TRANSFER_RESULTS.md` + the WRITUP "Cross-study
transfer" section); the Q1–Q5 narrative is the researcher's pending judgement.
Implementation spec: §8; phase log: §11. (Per project convention, `results/` is
gitignored; numbers are transcribed into the write-up.)

Complements `docs/WRITUP.md` ("Cross-study transfer — locked datasets"): that section
fixed the *protocol* (gene-space harmonization, label transfer, splits, metrics); this
document fixes the *implementation* — corpora, gene spaces, freeze ladder, determinism,
MPS budget, and the `VIAdapter` extension spec. Every scvi-tools API fact below was
verified against the installed 1.5.3 source in `.venv-ml` on 2026-12-10 (Appendix A).

## 1. Purpose

Extend the final 5-seed headline (scVI 0.827 ± 0.023 vs totalVI 0.924 ± 0.027 macro-F1,
donor-held-out on the Hao golden subset) with transfer-learning rows answering:

- **Q1** Does pretraining scVI on a large external RNA-only corpus improve recovery of
  Hao's protein-defined structure (same task gene space, same split, same metrics)?
- **Q2** How much of the +9.7-pt protein gap can RNA pretraining close?
- **Q3** Does corpus chemistry matter (Eryilmaz 3'-like vs Indonesia 5')?
- **Q4** For totalVI (no external ADT exists anywhere): does in-Hao scale pretraining
  (all 161,764 cells) beat from-scratch training on the 2,001-cell subset?
- **Q5** Cross-corpus: does immune structure transfer Eryilmaz ↔ Indonesia (the
  WRITUP "leave-one-study-out" promise)?

Non-goals: GSE151511 CAR-T (stretch, separate), foundation models Geneformer/scGPT
(separate plan), and any *training* of totalVI on external data (impossible — neither
corpus hosts ADT; see WRITUP).

## 2. Corpora

All three objects are Ensembl-keyed (verified: `var_names` are ENSG IDs in all three
files), so gene-space intersections are computed directly — no symbol conversion.

| Corpus | manifest key | cells | genes | donors | chemistry | batch key | label cols |
|---|---|---|---|---|---|---|---|
| Eryilmaz 2026 vaccine PBMC | `cellxgene_eryilmaz_vaccine_pbmc` | 354,958 | 35,476 | 15 | 3'-like (multiome/DOGMA) | `donor_id` | `cell_type` (22), `celltypes`, `subsets`, `Visit`, `Vaccine` |
| Fachrul Indonesia PBMC | `cellxgene_indonesia_pbmc` | 462,034 | 36,030 | 199 | 5' v2 | `donor_id` | `cell_type` (13), `author_cell_type` |
| Hao 2021 (target) | `hao2021_pbmc_multimodal` (merged) | 161,764 | 20,264 RNA + 228 ADT | 8 | 3' | `donor_id` | author `celltype.l1/l2/l3` |

Use the **curated** objects (`data/curated/cellxgene_*.h5ad` — derived from the
SHA-locked raw files via `scripts/ingest.py`), not `data/raw/`, so every input is a
reproducible function of locked inputs + committed code (AGENTS §3).

**Decision: pretrain each corpus separately; never pool Eryilmaz + Indonesia.**
Pooling would conflate the 5'-vs-3' chemistry difference, two donor pools, and two QC
pipelines into one reference, making attribution impossible. Indonesia is an *ablation*
(the 5' row), not an additive resource.

**Verified overlaps (2026-12-10, computed from the locked files):**

| pair | overlap | of A | of B |
|---|---|---|---|
| 191-gene panel vs each corpus | 191/191 | 100% | — |
| eryilmaz ∩ indonesia | 35,474 | 100.0% | 98.5% |
| eryilmaz ∩ hao | 20,074 | 56.6% | 99.1% |
| indonesia ∩ hao | 20,263 | 56.2% | 100.0% |

Consequences: (a) the 191-gene task space is *fully* present in both corpora — primary
rows need zero padding anywhere; (b) hao-full is (nearly) a subset of both corpora;
(c) the cross-corpus directions are near-symmetric (98.5% / 99.99% of the reference's
genes are present in the query — both above scvi-tools' 0.8 warning threshold, §3).

## 3. Gene-space design

Three gene sets, used consistently across all rows:

- **G1 = 191 antibody-target RNA genes** — the task space. The protein-defined
  structure is *defined* by these targets, and the headline (0.827 / 0.924) was
  measured on G1, so only G1 rows are directly comparable to the headline.
- **G2 = Hao's 20,264 RNA genes** (`hao2021_rna_cellxgene` var space) — the
  whole-transcriptome space (zero-shot probe rows).
- **G3 = the corpus's full gene set** (35,476 / 36,030) — the foundation-style
  pretrain space.

**Reference = the gene set the model was pretrained on.** scvi-tools 1.5.3 mechanics
(verified, Appendix A):

- `ModelCls.prepare_query_anndata(adata, reference_model=dir)` reorders the query to
  the reference's exact `var_names` and **zero-pads reference genes missing from the
  query**. It raises on zero overlap and emits a `UserWarning` when the query carries
  < 80% of reference genes (`MIN_VAR_NAME_RATIO = 0.8`; ratio = |query ∩ ref| / |ref|).
- `ModelCls.load_query_data(adata=prepared, reference_model=dir, ...)` then validates
  an exact var-name match (silent once prepared).

**The design rule that follows:** never fine-tune on a heavily zero-padded input.
Training on a matrix where most columns are forced to zero teaches the encoder dead
inputs and silently discards the pretrained signal. Hence:

- **G1 rows (primary):** reference = G1 (191 genes, exact match — no padding, no
  warning); fine-tune on the golden subset (also G1). Clean end-to-end.
- **G3 rows:** **frozen probe only** (F0, §4) — no training on the padded matrix. The
  documented ~43% zero columns (G2 ⊂ G3) are an accepted cost of *zero-shot* transfer,
  which is exactly what the row measures.
- **(Stretch only)** fine-tune on G2 → G3 (~57% real signal): included as optional
  R14, flagged in the output as "zero-padded fine-tune — interpret with care."

All query prep goes through `prepare_query_anndata` (or the auditable equivalent in §8)
— no manual reordering. The gene-overlap ratio and the padded-gene list are recorded in
the results JSON per row.

## 4. Model recipes

Architecture identity across reference → query is mandatory (the loaded state dict is
shaped by the reference). Therefore **`n_latent = 10` everywhere** (the headline anchor
uses 10 for both models; totalVI's own default of 20 is *not* used), same
`n_hidden`/`n_layers` defaults (128 / 1), and the same likelihoods as the headline
(`zinb` for scVI; `nb` + per-protein dispersion for totalVI).

### 4.1 Pretrain (once per reference; outside the seed loop)

| | scVI | totalVI |
|---|---|---|
| data | corpus (G1 or G3) | all-Hao (G1 + 228 ADT) |
| `setup_anndata` | `batch_key="donor_id"` | `batch_key="donor_id"`, `protein_expression_obsm_key="protein"` |
| lr | 1e-3 (default) | 4e-3 (default) |
| batch_size | 128 (default) | 256 (default) |
| max_epochs | 100 | 100 |
| train_size / validation_size | 1.0 / 0.0 (schedulers off → val unused) | same |

**P0-verified (2026-12-10, `results/calibration_mps.json`):** `train_size=1.0`
works for scVI as-is; for **TOTALVI it works only when
`reduce_lr_on_plateau=False`** — with the default `True` the train path requires
a validation loader and crashes (`DataSplitter.val_dataloader() … Found None`).
The recipe above already mandates both scheduler-off flags, so `1.0 / 0.0` is
valid for both models; no `0.9` fallback is needed.
| `shuffle_set_split` | **False** | **False** |
| `early_stopping` / `reduce_lr_on_plateau` | False / n/a | **False / False** (TOTALVI defaults are True — must be disabled) |
| KL warmup | defaults | defaults (documented in sidecar) |
| device | explicit `"mps"` (recorded in sidecar) | same |

After training: `model.save(dir, save_anndata=False)` — **never `save_anndata=True`**
(a 355k-cell AnnData would be embedded in the model directory, multi-GB). A sidecar JSON
records: n_obs, gene set, batch categories, device, scvi/torch/anndata versions, seed,
and the full recipe. The directory is gitignored (derived artifact); the sidecar + code
+ seed regenerate it (§5).

### 4.2 Fine-tune freeze ladder (verified `load_query_data` semantics, 1.5.3)

From `_set_params_online_update` (1.5.3; Appendix A), with `unfrozen=False`:
the parameters that **keep gradients** are the `l_encoder` (library size) and —
totalVI only, **always** — the protein background
`background_pro_alpha` / `background_pro_log_beta`. With
`freeze_expression=True`/`freeze_decoder_first_layer=True` (the defaults) ALL
linear layers of each `FCLayers` block receive gradient-zeroing hooks (1.5.3
hooks every layer when the flag is set; with the recipe's `n_layers=1` the
first layer is the only layer, so this is the full scArches freeze).
BatchNorm freezes when the flag is set (`momentum=0` + weight/bias
`requires_grad=False`), Dropout → p=0 with `freeze_dropout=True`.
(`_embeddings_dict` batch embeddings keep grad in the generic rule, but with
`batch_representation="one-hot"` — the scVI/totalVI default — no such
parameter exists in the module, so the rule is vacuous here.)

| Variant | flags | what trains | use |
|---|---|---|---|
| **F0** frozen probe | `load_query_data` + **no `train()`** | nothing | zero-shot; the pure transfer row |
| **F1** partial (scArches default) | defaults + `freeze_dropout=True` | l_encoder (+ protein background for totalVI) — **not the z latent: F1 ≡ F0 (verified, max latent diff 0.0)** | default fine-tune; the procedural control row |
| **F1b** partial + BN adapt | F1 + `freeze_batchnorm_encoder=False` | F1 + encoder BN running stats (latent shifts ~1e-4) | distribution-shift sensitivity |
| **F2** full | `unfrozen=True` | everything (latent shifts ~1e-2 at 2 ep tiny; more at 100) | aggressive fine-tune |

The ladder's scientific content: F0 (zero-shot) vs F1b (BN adapts) vs F2
(full) — F1 is retained as the control proving the fine-tune procedure itself
(leaving l_encoder/embeddings/background trainable) cannot move the z latent
in the 1.5.3 implementation.

Fine-tune recipe (single, **no search** — the ladder is the experiment, not the
hyperparameters): `lr = pretrain_lr / 10` (1e-4 scVI / 4e-4 totalVI),
`max_epochs = 100`, `batch_size` as §4.1, `shuffle_set_split=False`, schedulers off,
data = golden-subset **train-donor cells only** (1,565; test donors never touch the
fine-tune).

`freeze_dropout=True` deliberately deviates from the scArches paper (dropout on) — the
project's 5-seed protocol demands deterministic fine-tuning (AGENTS §1/§4).

### 4.3 totalVI is Hao-restricted

Neither corpus hosts ADT (Eryilmaz: RNA-only despite the paper's DOGMA-Seq surface
protein; Indonesia: RNA-only), so totalVI has **no external transfer** — confirmed
against both manifest entries. totalVI rows therefore test in-Hao scale: pretrain on
all 161,764 cells (8 donors) or on the 6 train-donors only (~121k, strict variant),
fine-tune on the golden subset, evaluate on the held-out 2 donors. Pretraining on all
8 donors *does* include test-donor cells — declared **in-study transfer** (the point of
the row is scale, not leakage-freedom); the strict 6-donor variant is the clean claim.

## 5. Determinism protocol

- **SEED = 20200208** (`scseqfm.config.SEED`) sets torch/numpy/lightning in every
  `train()` call. Per-seed offsets (`SEED+s`, s = 0..4) apply **only** to the
  `donor_split` shuffle and the LogReg `random_state` — exactly as in the headline.
- **References persist:** each reference is pretrained once, saved, and reloaded for
  every fine-tune/eval run, so all 5 seeds of a row use bit-identical reference
  weights. (The headline refits in memory per seed — fine at 1,565 cells, untenable at
  355k.)
- **Device pinned to `"mps"`** (never `"auto"`), recorded per row in the results JSON.
  A row must never mix devices; an MPS-unavailable machine runs the full recipe on CPU
  and labels its output accordingly (different numbers, different row suffix — never
  silently mixed into the MPS table).
- **`get_latent_representation(..., give_mean=True, mc_samples=1)`** — pinned
  explicitly (mc_samples is inert with `give_mean=True`, but pinned for the record).
- **Known residual non-determinism:** MPS kernels are not bit-guaranteed (documented in
  `vi.py` and WRITUP). Consequence: a full re-run may drift in last digits; **commit
  the metrics, not the weights** — no SHA lock on model directories (AGENTS §2/§3:
  byte-exact float assertions are cross-platform unstable). Derived artifacts lock
  *code + seed + config*, and the regeneration procedure is in §11.

## 6. Evaluation protocol (mirrors the headline exactly)

Target = Hao golden subset (`tests/golden/hao_subset_ci.h5ad`: 2,001 cells, 8 donors);
labels = author `celltype.l1`; donors = `donor_id`. `donor_split(test_fraction=0.2,
seed=SEED+s)` → donor-held-out; the test side varies by seed (436–648 cells;
donor sizes vary 172–349, greedy fill to a ≥400-cell target). Metrics: macro-F1,
rare-type recall (support ≤ 50), ECE, Brier; 5 seeds; mean ± std. The transfer rows
therefore land in the *same table* as the 0.827 / 0.924 controls with the same cells
and split — any delta is attributable to the reference, nothing else.

Cross-corpus rows (R11–R12) evaluate instead on **curated ~2,000-cell fixtures** of
each corpus (same selection policy as `make_golden_subset.py`: stratified
label × donor, rare-class floor 200, seed 20200208), committed to `tests/golden/`
with their selection CSVs (AGENTS §2/§5: new deterministic behavior ships with its
golden fixture in the same commit). Labels come from the manual curation maps (§9).

### Row matrix

| Row | Model | Reference (pretrain) | Space | Fine-tune | Query / eval |
|---|---|---|---|---|---|
| R0a | scVI | — (from scratch) | G1 | — | golden subset (control; re-run, expect ≈ 0.827) |
| R0b | totalVI | — (from scratch) | G1+ADT | — | golden subset (control; expect ≈ 0.924) |
| R1 | scVI | Eryilmaz | G1 | F0 | golden subset |
| R2 | scVI | Eryilmaz | G1 | F1 | golden subset |
| R3 | scVI | Eryilmaz | G1 | F1b | golden subset |
| R4 | scVI | Eryilmaz | G1 | F2 | golden subset |
| R5 | scVI | Indonesia | G1 | F2 | golden subset (5' chemistry ablation) |
| R6 | scVI | Eryilmaz | G3 | F0 | hao-full 20,264 (zero-padded to G3; documented) |
| R7 | scVI | Indonesia | G3 | F0 | hao-full 20,264 |
| R8 | totalVI | all Hao (8 donors) | G1+ADT | F1 | golden subset |
| R9 | totalVI | all Hao (8 donors) | G1+ADT | F2 | golden subset |
| R10 | totalVI | Hao minus 2 test donors | G1+ADT | F2 | golden subset (strict) |
| R11 | scVI | Eryilmaz | G3 | F2 | Indonesia fixture (cross-corpus) |
| R12 | scVI | Indonesia | G3 | F2 | Eryilmaz fixture (cross-corpus) |

Stretch (only if budget allows): **R13** = R2 with pretrain `batch_key`
`"donor_id"` → `"donor_id×Visit"` (Eryilmaz longitudinal design, §10.4);
**R14** = R6 with F2 fine-tune on the zero-padded matrix (§3 stretch).

## 7. MPS compute budget

### 7.1 Measured calibration (2026-12-10, `scripts/calibrate_mps.py`)

5,000-cell seeded slices, 5 timed epochs each, MPS (torch 2.15.0 / scvi-tools
1.5.3), steady s/epoch = median excluding the warmup epoch; extrapolated linearly
in cell count to the full corpus (100-epoch pretrain cap):

| job | genes | steady s/ep @5k | s/ep @full | **100 ep @full** | RSS |
|---|---|---|---|---|---|
| scVI pretrain, Eryilmaz G3 | 35,476 | 0.75 | ~53 | **1.47 h** | 1.0 GB |
| scVI pretrain, Eryilmaz G1 | 191 | 0.19 | ~14 | **0.38 h** | 1.2 GB |
| scVI pretrain, Indonesia G3 | 36,030 | 0.76 | ~70 | **1.95 h** | 1.5 GB |
| scVI pretrain, Indonesia G1 | 191 | 0.20 | ~19 | **0.52 h** | 1.8 GB |
| totalVI pretrain, all Hao | 191+228 | 0.42 | ~13.5 | **0.37 h** | 2.5 GB |
| totalVI pretrain, 6-donor Hao | 191+228 | 0.42 | ~10 | **~0.28 h** | 2.5 GB |

**References sum ≈ 5.0 h; + fine-tunes/eval ≈ 0.3 h → total ≈ 5.3 h** (user
approved a 3–5 h window, 2026-12-10). The scVI per-epoch cost scales with the
gene space, not just cell count — the G3 references cost 3.8× more per cell than
the 191-gene headline run, which the headline-based estimate in plan v1 missed
(this calibration is why it exists). **Lever if margin is wanted:** cap the two
G3 references (R6/R7 zero-shot rows only) at 50 epochs → saves ~1.7 h, total ≈
3.8 h. The 100-epoch cap is the default.

**Final run config ("Balanced", user-approved 2026-12-10):** the two G3
references at **50 epochs** AND R10's five per-seed strict 6-donor totalVI
references at **50 epochs** each (0.38 + 0.74 + 0.52 + 0.97 + 0.37 + 5×0.14 +
fine-tunes/eval 0.30 ≈ **4.0 h** — inside the approved 3–5 h window). The
100-epoch values remain the documented quality floor; the override is recorded
in `results/transfer.json` (`config.epochs`, `config.balanced`) and
`scripts/run_transfer.py` defaults to it (`--g3-epochs/--strict-epochs`
override back to plan defaults).

The v1 estimates (24 min / 31 min for the G3 scVI pretrains) are void; the
measured table above is the budget of record. `results/calibration_mps.json`
(gitignored) holds the raw numbers; re-run the script if the machine changes.

### 7.2 Fine-tune / eval cost (1,565–2,000 cells)

Per the headline runtimes (400 ep @1,565 cells: scVI 24.9 s, totalVI 85.2 s),
100-epoch fine-tunes cost ~6 s (scVI) / ~21 s (totalVI) each; 11 fine-tune rows
× 5 seeds + cross-corpus rows + latent extraction + LogReg ≈ 15 min total.

## 8. Implementation spec

All new code lands in `src/scseqfm/models/vi.py` + `scripts/`; scvi stays lazy-imported
(AGENTS §3b: the 3.9 test venv must keep importing the package; new scvi-gated tests
use `pytest.importorskip("scvi")` and run in `.venv-ml`).

### `VIAdapter` (today: from-scratch `fit` / `embed` only; no save/load)

- `pretrain(adata, batch_key=None, gene_set=None, max_epochs=100, lr=None, out_dir, device)`:
  subset to `gene_set` (G1/G3; for totalVI the ADT stays in `obsm`), `setup_anndata`
  with the §4.1 args, train with the determinism flags, `save(out_dir,
  save_anndata=False)`, write the sidecar JSON, return `out_dir`.
- `finetune(query_adata, reference_dir, variant="f1", max_epochs=100, lr=None, device)`:
  `q = ModelCls.prepare_query_anndata(query_adata, reference_model=reference_dir,
  inplace=False)`; log the overlap ratio + padded genes; `load_query_data(adata=q,
  reference_model=reference_dir, unfrozen=(variant == "f2"), freeze_* per §4.2, ...)`;
  `train(...)` per §4.2; keep `self._adata = q` so `embed()` works unchanged.
- `embed(adata=None, ...)`: today it ignores its `X` argument — extend it to accept an
  explicit query AnnData (used after `finetune`); the default (fitted object) is
  preserved for the from-scratch path. Always
  `get_latent_representation(adata=..., give_mean=True, mc_samples=1)`.
- `align_gene_space(query_names, reference_names)` — **pure** (numpy/pandas, no scvi):
  returns `(reordered_query, zero_padded_genes, ratio)`; used for the pre-flight check
  and the per-row record. Zero overlap → `ValueError` before any torch work. This
  helper is testable in `.venv` (3.9) and gets a golden fixture (AGENTS §4/§5).

### `scripts/run_transfer.py` (new harness driver)

- Reuses `run_evaluation.run_model` / `evaluate_classifier` / `LogRegClassifier`
  (import, don't copy); adds a `--rows` selector, `--refs-dir`, `--seeds 5`.
- Per row, records: device actually used, gene-overlap ratio, padded-gene count,
  n_train / n_test, donor counts, per-seed metrics, wall time.
- **Resumable:** skips rows already present in `results/transfer.json` unless
  `--force`; writes incrementally (crash-safe overnight run).
- Output: `results/transfer.json` — gitignored like `eval_subset.json`; the final
  table is transcribed into `docs/WRITUP.md` (P5).

**BUILT (P1b, 2026-12-10/11).** The driver exists with the spec above, plus:
`--dry-run` (lightweight pre-flight: input presence, shapes, per-row gene-space
overlap — runs in the 3.9 venv, no torch), `--slice N` (smoke runs), `--force`,
and the Balanced-epoch defaults. Reference dirs live under `models/refs/`
(gitignored). Execution is separated from the AI coding session by design
(memory): the coding side builds + commits; the user runs:

```bash
# pre-flight (safe anywhere; ~5 s)
./.venv/bin/python scripts/run_transfer.py --dry-run --device mps
# fast smoke: one from-scratch row, CPU, 1 seed (~2–5 min)
./.venv-ml/bin/python scripts/run_transfer.py --rows R0a --seeds 1 \
    --device cpu --out results/transfer_smoke.json
# full-flow smoke: all rows, CPU, tiny (~30 min)
./.venv-ml/bin/python scripts/run_transfer.py --rows all --seeds 1 \
    --device cpu --slice 300 --out results/transfer_smoke.json
# the real overnight run (MPS; resumable — re-run the same command after a crash)
./.venv-ml/bin/python scripts/run_transfer.py --rows all --seeds 5 --device mps
```

### Tests

- `.venv-ml` (scvi-gated): tiny synthetic two-study transfer on CPU — 120 + 60 cells,
  overlapping but non-identical var_names; assert pretrain → save →
  finetune(F0/F1/F2) → `embed` shapes; assert the F0 latent is stable across two fresh
  loads (CPU, `assert_allclose` atol 1e-8 per AGENTS §2); assert zero-overlap raises;
  assert the < 80%-ratio path warns.
- `.venv` (both CI legs): golden test for `align_gene_space` (reorder / pad / ratio /
  raise).
- The full 5-seed transfer matrix is **never** in CI (hours, MPS-dependent) — it is a
  local script, recorded in `docs/`.

## 9. Label curation (cross-corpus rows) — APPROVED 2026-12-10

Per the WRITUP protocol, labels transfer by **manual curation, not string matching**.
The approved maps are committed at
`data/manifests/label_maps/{cellxgene_indonesia_pbmc,cellxgene_eryilmaz_vaccine_pbmc}.yaml`
(provenance next to the lock file); each covers 100% of source classes, one entry per
source class, with comments. Project L1 vocabulary (Hao `celltype.l1`):
Mono, CD4 T, CD8 T, DC, NK, B, other T, other.

- **Indonesia** maps `author_cell_type` (13 classes — verified 1:1 with the ontology
  `cell_type` by crosstab; the authors' own annotation): CD4+ T → `CD4 T`;
  CD8+ T / Naïve CD8+ T → `CD8 T`; NK → `NK`; CD14+ / CD16+ monocytes → `Mono`;
  Memory B / Naïve B / Plasma → `B` (plasma: no project L1 class — approved);
  DC / pDC → `DC`; Platelet → `other` (Hao's `other` includes platelets);
  **Proliferating T/NK** (1,957 cells; the ontology "lymphocyte" class) → `other`
  (mixed T+ NK population — approved, keeps the `other T` bucket pure).
- **Eryilmaz** maps the authors' 16-class merged **`celltypes`** column (verified 1:1
  partition of the 22-class ontology `cell_type` by crosstab; cleaner than mapping
  the ontology directly): T CD4 Naive / Memory / Treg → `CD4 T`; T CD8 Naive
  (= thymocytes) / Memory → `CD8 T`; NK → `NK`; Monocyte CD14 / CD16 → `Mono`;
  B Naive / Memory / PC → `B` (plasma — approved); DC (= cDC1 + pDC + CD141⁺ +
  Axl⁺) → `DC`; T GD / T Mait / T DN → `other T` (T DN = mature CD4⁻CD8⁻ αβ T —
  approved); HSC (386 cells) → `other` (approved).
- **Hao** keeps the author's `celltype.l1` — no map.

Caveat recorded for the write-up: the `other` class has a different composition per
corpus (Indonesia: platelet + Proliferating T/NK; Eryilmaz: HSC; Hao: platelets +
unassigned) — per-class breakdowns are reported alongside each macro-F1 so the
catch-all cannot hide a transfer effect.

## 10. Risks and open questions

1. **5'-vs-3' chemistry (Indonesia):** 5' v2 expression profiles differ from Hao's 3'
   at the gene level; R5/R7/R12 may transfer less — *that is the measurement*. Do not
   read a low number as "5' data is bad"; it is the corpus the question asks about.
2. **Catastrophic forgetting:** F2 on 1,565 cells may overwrite the pretrained signal;
   the F0 → F1 → F1b → F2 ladder exists to measure exactly this. Expectation
   (unverified): F1/F1b dominate. A full-F2 win *or* loss is publishable; both are
   reported.
3. **Batch-composition mismatch:** the reference saw 15/199 donor batches; the Hao
   query has 8 unseen ones (the load path extends the registry with
   `extend_categories=True` — verified in `_archesmixin.py`), so new batch embeddings
   are learned from scratch on 1,565 cells. With BN frozen and lr/10 the shift is
   gentle; F1b is the sensitivity check.
4. **Eryilmaz longitudinal design:** pretrain `batch=donor_id` ignores Visit
   (pre/post vaccine) — the post-vaccine state is a distinct population. R13
   (`batch=donor_id×Visit`) tests whether batch-correcting for it helps transfer to
   Hao (vaccine-naive donors).
5. **MPS non-determinism:** re-runs may drift in last digits; the results JSON is the
   artifact (§5). Do not chase byte-identical latents across runs (AGENTS §2 lesson).
6. **Corpus QC:** use the locked curated files as-is (curated CELLxGENE collections;
   Indonesia ships precomputed `percent.mt` / `final.doublet_type` if a QC-filtered
   variant is ever wanted — a *documented extension*, never a silent filter).
7. **totalVI is the long pole** (~2.3 h of the ~3 h budget); if the Mac is shared,
   schedule the two totalVI references back-to-back.

## 11. Execution phases + pre-registered success criteria

- **P0 (≈ 0.5 d) — DONE 2026-12-10:** label maps written + user-approved (§9);
  MPS 5k-cell calibration run (`scripts/calibrate_mps.py` → §7.1 measured table;
  the v1 headline-based estimates were off 3.5× for G3 and are void);
  `train_size=1.0` smoke test (works for scVI; TOTALVI gated on
  `reduce_lr_on_plateau=False` — §4.1); count-layer check: **curated corpus
  objects carry raw counts in `X`** (`.raw`/`layers` empty; verified integer
  counts, `curated.X == raw.raw.X` by h5py cross-check on Eryilmaz).
- **P1 (≈ 1–2 d) — DONE 2026-12-10/11** (`32f99f1` P1a + P1b commit): §8 code +
  tests (`tests/test_models_vi_transfer.py`, `tests/test_gene_space.py`,
  `tests/test_label_maps.py`, `tests/test_cross_subset.py`; suites: `.venv`
  155 passed/2 skipped, `.venv-ml` 183 passed); cross-corpus golden fixtures
  committed (`tests/golden/cellxgene_{eryilmaz,indonesia}_subset_ci.h5ad` +
  selection CSVs, via `make_golden_subset.py --build cross`); `VIAdapter`
  transfer API; `scripts/run_transfer.py` driver.
- **P2/P3 — DONE 2026-12-11 (one overnight MPS run, user-launched):**
  `run_transfer.py --rows all --seeds 5 --device mps` — references first
  (scVI G1/G3, totalVI all-Hao, then per-seed strict totalVI refs as R10 needs
  them), rows R0a–R12 in plan order; `results/transfer.json` written
  incrementally (crash-safe). Post-run: `scripts/fix_stale_seeds.py` pruned the
  stale smoke-run seed (slice-mixed contamination — WRITUP failure cases); the
  clean file's anchors recover the headline (R0a 0.8244 ± 0.0230, R0b 0.9264 ±
  0.0246, 5 seeds each). Matrix transcribed → `docs/TRANSFER_RESULTS.md`.
- **P4 (folded into P1b — DONE 2026-12-11):** cross-corpus golden fixtures
  committed (above); rows R11–R12 ran within the completed P2/P3 run.
- **P5 — mechanically DONE 2026-12-11; Q1–Q5 narrative PENDING (researcher):**
  `scripts/transcribe_transfer.py` → `docs/TRANSFER_RESULTS.md` (row table +
  criteria verdicts); the WRITUP "Cross-study transfer" section carries the
  R0a–R12 table + mechanical verdicts (Q1 = "no"); `docs/AI_USAGE.md` entries +
  README pointer done. Remaining: the researcher's Q1–Q5 narrative (WRITUP
  placeholder), then push.
- **P2/P3 precondition VALIDATED (2026-12-11, commit `b211bb2`):** the full
  14-row matrix passed `run_transfer.py --rows all --seeds 5 --device mps
  --dry-run` end-to-end — all seven inputs present with correct shapes; G1 rows
  100% overlap; R6/R7 the documented ~56% ref-overlap + ~15.4–15.8k zero-pad;
  R11/R12 cross-transfer overlaps correct ("dry run OK — safe to launch"). Fixed
  a latent R10 crash en route (`merged[keep.to_numpy()]` → `merged[keep]`;
  `np.isin` on a pandas Series returns a raw ndarray with no `.to_numpy()`) — it
  would have raised `AttributeError` ~3 h into the overnight run and no test
  caught it. Suites green: `.venv` 162 passed/2 skipped, `.venv-ml` 195 passed.
  **The run is user-launched (memory separation, AGENTS.md); nothing here runs it.**

**Pre-registered (before P2 runs; the goalposts do not move after):**

1. A pretrain variant **helps** if it lifts scVI macro-F1 ≥ **+2.0 pt** over R0a
   (0.827; the seed σ is 0.023, so +2 pt is a deliberate visibility floor, not a
   significance test) **without** dropping rare-type recall below 0.70.
2. **Negative results are results:** if every variant lands within R0a's σ, the answer
   to Q1 is "no" — recorded verbatim, with the F0/F1/F2 spread as the evidence.
3. The gap-closure fraction (Q2) is reported as
   (best variant − 0.827) / (0.924 − 0.827).
4. totalVI in-Hao pretrain (R8–R10) is judged against R0b the same way.

**Verdicts (rendered mechanically 2026-12-11 from the clean `results/transfer.json`
via `scripts/transcribe_transfer.py`; goalposts did not move):** criterion 1/2 →
Q1 = **"no"** (no scVI golden variant clears +2.0 pt over the 0.827 anchor; best
R5 f2 = 0.8103, −1.7 pt); criterion 3 → gap-closure **−17.2%**; criterion 4 →
R9 (f2) = 0.9359 vs the 0.924 anchor (+1.2 pt). Full tables:
`docs/TRANSFER_RESULTS.md`; the Q1–Q5 narrative is the researcher's pending
judgement (WRITUP placeholder).

---

## Appendix A — scvi-tools 1.5.3 transfer API (verified 2026-12-10 in `.venv-ml`)

`SCVI.load(dir_path, adata=None, accelerator="auto", device="auto", prefix=None, ...)`;
`TOTALVI.load(...)` has the same shape. `model.save(dir_path, prefix=None,
overwrite=False, save_anndata=False, ...)` — `save_anndata=True` embeds the full
AnnData (never use it for 355k-cell references).

`load_query_data(adata=None, reference_model=None, registry=None,
inplace_subset_query_vars=False, accelerator="auto", device="auto", unfrozen=False,
freeze_dropout=False, freeze_expression=True, freeze_decoder_first_layer=True,
freeze_batchnorm_encoder=True, freeze_batchnorm_decoder=False, freeze_classifier=True,
transfer_batch=True, datamodule=None)`:

- `unfrozen=True` overrides all freeze flags → every parameter trainable.
- Defaults (`unfrozen=False`) freeze via `_set_params_online_update`: with
  `freeze_expression=True` / `freeze_decoder_first_layer=True` (the defaults),
  **every** linear layer of each `FCLayers` block gets a gradient-zeroing hook
  (1.5.3 skips only the FIRST layer when the flag is False). The 1.5.3 VAE
  nests its `FCLayers` as `z_encoder.encoder` / `l_encoder.encoder` (SCVI) or
  `encoder` / `decoder` (totalVI), so the `"fc_layers" in key` rules match via
  the `fc_layers` child. Grad-keeping params = `l_encoder` and (totalVI,
  **always**) `background_pro_alpha` / `background_pro_log_beta`;
  `_embeddings_dict.*` would also keep grad, but with
  `batch_representation="one-hot"` (default) no such parameter exists in the
  module. `freeze_dropout=True` → dropout p=0; `freeze_batchnorm_encoder=True`
  → BatchNorm `momentum=0` + weight/bias `requires_grad=False`. Net effect on
  the SCVI/totalVI z latent (verified): **f1 ≡ f0** (the z encoder is
  functionally frozen; l_encoder/background do not enter the z path).
- `freeze_classifier` / `transfer_batch` apply to SCANVI / SYSVI only — inert here.
- `load_query_data` calls `model.module.eval()` after loading and sets
  `is_trained_ = False` (on which `get_latent_representation` raises — the
  adapter sets the public `model.is_trained = True`; the weights ARE the
  trained reference's). Verified: the module sits in EVAL mode after both
  `fit()` and `load_query_data`.
- `save(dir, save_anndata=False)` writes a single `model.pt` (registry + state
  dict) in 1.5.3.
- Query batch categories missing from the reference are **extended** (the load path
  re-runs `setup_anndata(..., extend_categories=True, allow_missing_labels=True)` with
  the saved setup args) — the query AnnData must carry the batch column under the
  *same name* the reference used.
- **totalVI protein channels must match the reference exactly** (names + count):
  the setup re-run raises `ValueError` on a column-count or column-name
  mismatch (`prepare_query_anndata` does not touch the protein obsm). The
  adapter additionally checks the original query's channels against the loaded
  registry (`_check_protein_names`) as defense in depth.
- Query integration requires models trained with scvi ≥ 0.8 — satisfied (1.5.3).

`prepare_query_anndata(adata, reference_model, return_reference_var_names=False,
inplace=True)` (static): zero-pads + reorders the query to the reference's exact
var_names; raises on zero overlap; `UserWarning` when |query ∩ ref| / |ref| < 0.8
(`MIN_VAR_NAME_RATIO`).

`train(...)` — **asymmetric in 1.5.3**: the generic (SCVI)
`train(max_epochs, accelerator, train_size, validation_size,
shuffle_set_split, batch_size=128, early_stopping=False, plan_config,
plan_kwargs, trainer_config, **trainer_kwargs)` has **no `lr` parameter** —
the learning rate belongs to the `TrainingPlan` (default 1e-3) and must go
through `plan_kwargs={"lr": ...}`; passing `lr=` leaks into Lightning's
Trainer and raises. `TOTALVI.train(..., lr=0.004, batch_size=256,
early_stopping=True, reduce_lr_on_plateau=True, ...)` keeps an explicit `lr`
parameter; its `early_stopping` / `reduce_lr_on_plateau` True-defaults are the
ones this plan explicitly disables.
`get_latent_representation(adata=None, indices=None, give_mean=True, mc_samples=5000,
batch_size=None, return_dist=False, ...)` — `mc_samples` is inert with
`give_mean=True`; the plan pins 1.
