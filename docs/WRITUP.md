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
20200208–20200212; `donor_split(test_fraction=0.2)` fills the test side to
≥ 400 cells greedily, so per-seed test counts vary: 648/548/436/521/436
(2–3 test donors; seeds 20200210/20200212 pick the same P3+P6 pair →
identical metrics); scVI/totalVI trained in `.venv-ml`, torch 2.15.0 /
scvi-tools 1.5.3, MPS with fallback).

| Model | Modality | Macro-F1 | Rare-type recall | ECE | Brier | Runtime |
|-------|----------|----------|------------------|-----|-------|---------|
| scVI latent + LogReg | RNA | **0.827 ± 0.023** | 0.769 ± 0.057 | 0.033 ± 0.006 | 0.130 ± 0.018 | 25s |
| Geneformer V2 zero-shot + LogReg | RNA | 0.818 ± 0.038 | 0.760 ± 0.084 | 0.056 ± 0.011 | 0.131 ± 0.021 | 7s |
| scGPT zero-shot + LogReg | RNA | 0.749 ± 0.025 | 0.649 ± 0.095 | 0.208 ± 0.015 | 0.258 ± 0.031 | 5s |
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

**Geneformer V2 zero-shot row (first run 2026-12-13).** The frozen
Geneformer-V2-104M BERT (`src/scseqfm/models/geneformer.py`) embeds the same
2,001-cell golden subset on the same 5 seeds / donor splits; LogReg reads the
mean-pooled last-layer latent. Zero-shot, no training: **0.8183 ± 0.0377**
macro-F1, rare-type recall 0.7599 ± 0.0835, ECE 0.0559 ± 0.0105, Brier
0.1313 ± 0.0205; ~7 s/seed on CPU (deterministic; pinned by
`tests/test_geneformer_adapter.py`, 17 tests). 189/191 task-space genes are
in the V2 vocabulary; the 2 out are dropped by the official genelist-filter
semantics (mirrored by the port). Mechanical observations for the researcher:
the zero-shot transformer lands within ~1 pt of from-scratch scVI (0.818 vs
0.827) with a comparable rare-type recall (0.760 vs 0.769), at ~7 s vs 25 s;
its ECE is ~1.7× scVI's (0.056 vs 0.033) while the Brier is similar
(0.131 vs 0.130). The scientific narrative (what this means for the headline
question) is the researcher's judgment per `docs/AI_USAGE.md`.

**scGPT zero-shot row (first run 2026-12-14).** The frozen scGPT
TransformerModel (`src/scseqfm/models/scgpt.py`; scGPT 0.2.4 PyPI + torch
2.3.1 + torchtext 0.18.0 — a third pinned env `.venv-scgpt`, rationale in
`requirements-scgtxt.txt`) embeds the same 2,001-cell golden subset on the
same 5 seeds / donor splits; LogReg reads the L2-normalized `<cls>` 512-d
embedding. Zero-shot, no training: **0.7486 ± 0.0252** macro-F1, rare-type
recall 0.6491 ± 0.0949, ECE 0.2078 ± 0.0147, Brier 0.2575 ± 0.0309; ~5 s/seed
on CPU. Embeddings are **bit-identical to the official
`get_batch_cell_embeddings` path** (pinned by `tests/test_scgpt_adapter.py`,
13 tests, run in `.venv-scgpt`; the symbol-keyed vocabulary maps 191/191
task-space genes — better coverage than Geneformer's 189/191 — via the
committed fixture `tests/golden/scgpt_task_space_symbols.json`). Mechanical
observations for the researcher: scGPT zero-shot lands ~7 pts below
Geneformer/scVI on macro-F1 (0.749 vs 0.818/0.827) with markedly worse
calibration (ECE 0.208 vs 0.056/0.033; Brier 0.258 vs 0.131/0.130) — the
`<cls>`-pooled embedding is a coarser cell summary than Geneformer's
mean-pooled last layer or scVI's latent; the scientific narrative (what this
means for the headline question) is the researcher's judgment per
`docs/AI_USAGE.md`. **MPS caveat:** scGPT 0.2.4 + torch 2.3.1 raise
`NotImplementedError: aten::_nested_tensor_from_mask_left_aligned` on MPS —
the op is unimplemented there and `torch.nn.TransformerEncoder` calls it
whenever `src_key_padding_mask` is not None (the official path always passes
one, even with zero padding). This affects the official path equally; the S0
row therefore runs on CPU (deterministic, matching the Geneformer row).
`PYTORCH_ENABLE_MPS_FALLBACK=1` is the documented workaround if MPS is ever
required.

### Geneformer fine-tune ladder G0–G3 (run 2026-12-13): golden subset, donor-held-out — FINAL 5-seed mean ± std

User-launched CPU run (`scripts/run_gf_finetune.py --rows all --seeds 5
--device cpu`, 21:24–22:03, ~39 min wall — within the ~42-min budget;
device=cpu per the pre-registered MPS-drift rule, GF_FINETUNE_SPEC §7). Same
2,001-cell fixture, same 5 donor-split seeds, identical metrics as the
headline. G0 is the zero-shot control; G1–G3 are the freeze ladder (head /
last-4-layer partial / full).

| Row | Variant | Macro-F1 | Rare-type recall | ECE | Brier |
|-----|---------|----------|------------------|-----|-------|
| G0 | zero-shot frozen + LogReg (control) | 0.818 ± 0.038 | 0.760 ± 0.084 | 0.056 ± 0.011 | 0.131 ± 0.021 |
| G1 | frozen backbone + trained linear head | 0.796 ± 0.020 | 0.704 ± 0.056 | 0.072 ± 0.012 | 0.162 ± 0.022 |
| G2 | last-4-layer partial fine-tune + head | **0.829 ± 0.018** | 0.782 ± 0.028 | 0.080 ± 0.014 | 0.120 ± 0.018 |
| G3 | full fine-tune + head | **0.852 ± 0.034** | 0.784 ± 0.043 | 0.091 ± 0.034 | 0.109 ± 0.036 |

**G0 reproduces the committed zero-shot row exactly** (0.8183/0.7599/0.0559/
0.1313 vs the headline table's 0.818/0.760/0.056/0.131) — two independent
drivers (`run_evaluation.py`'s Geneformer path vs `run_gf_finetune.py`) agree
to four decimals: harness + CPU determinism confirmed. The 20200210/20200212
seed collision (same P3+P6 pair) appears again, identically on every row.

**Pre-registered criteria verdicts (GF_FINETUNE_SPEC §6; goalposts did not
move):**

1. **Machinery control |G1 − G0| ≤ 0.02 — FAILED by 0.0024** (|0.7959 −
   0.8183| = 0.0224). Recorded verbatim per pre-registration. Mechanical
   observation: G1 is worse than G0 on all four metrics (F1, rare recall, ECE,
   Brier) — consistent with a classifier-recipe difference (G0 = sklearn LogReg
   default L2, C=1.0; G1 = AdamW-trained head on 1,565 cells, under-
   regularized), not a feature-extraction failure (the frozen features are
   identical by construction). Whether to chase the head recipe is the
   researcher's call; the criterion fail is recorded, not waved through.
2. **"Fine-tune helps" (G3 ≥ G0 + 0.02, rare-type recall ≥ 0.70) — PASSED.**
   G3 = 0.8517 ≥ 0.8383; rare-type recall 0.784 ≥ 0.70. G3 − G0 = **+3.3
   points**.
3. **Negative-result clause — not triggered** (criterion 2 passed).
4. **Gap-closure fraction = +31.8%** ((0.8517 − 0.818)/(0.924 − 0.818)) —
   the first *positive* gap-closure number in the project (the scVI ladder was
   −17.2%). G3 = 0.852 is the best RNA-only macro-F1 recorded so far (scVI
   0.827, Geneformer zero-shot 0.818, scGPT 0.749).
5. **Calibration tripwire (ECE > 0.11 or Brier > 0.26) — not fired at row
   means.** Per-seed note: seed 20200208 (the 3-test-donor split, 648 test
   cells) has the highest ECE on every row (0.067/0.076/0.105/0.154 for
   G0–G3); G3's mean ECE (0.091) stays under the tripwire.

**Mechanical observations.** ECE rises monotonically along the ladder
(0.056 → 0.072 → 0.080 → 0.091) while G3's Brier is the best of the four
(0.109) — fine-tuning buys F1 at the cost of confidence calibration (a known
small-data fine-tune effect: 1,565 cells / 104 M params), not a bug. G2
(partial, last 4 layers) = 0.829 sits +0.002 above the scVI anchor 0.827 —
within seed noise (σ 0.018); the first fine-tune variant to touch the
from-scratch anchor, but not a clear win. All splits sum to 2,001 (no slice
contamination; the driver's guard was not needed). Split-size note:
`donor_split`'s test side varies by seed (436/521/548/648 cells over the
five seeds; seed 20200208 draws 3 test donors) because donor sizes vary
172–349 and the greedy fill stops at the ≥400-cell target — the
"1,565 / 436 per seed" phrasing in earlier planning docs was an
over-generalization from `eval_subset.json`'s single recorded split
(corrected there and in GF_FINETUNE_SPEC/FINETUNE_PLAN/AI_USAGE on
2026-12-14).

**Narrative: TODO (researcher).**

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
extension spec, and pre-registered success criteria.

**Results (2026-12-11, executed).** The full row matrix R0a–R12 has been run
(5 seeds, MPS; `.venv-ml`, scvi-tools 1.5.3 / torch 2.15.0). The mechanical
transcription — row table + pre-registered §11 criteria verdicts, clean-seed
means — is generated by `scripts/transcribe_transfer.py` into
`docs/TRANSFER_RESULTS.md`; the row table is reproduced below (stale smoke-run
seeds pruned first via `scripts/fix_stale_seeds.py` — see Failure cases).
**Anchor cross-check:** the run reproduces the registered anchors — R0a (scVI
from scratch) = **0.8244 ± 0.0230** vs headline 0.827; R0b (totalVI from
scratch) = **0.9264 ± 0.0246** vs headline 0.924 (5 seeds each).

| Row | Model | Ref | Variant | Target | n | Macro-F1 | Rare recall | ECE | Brier | Runtime | Δ vs R0a | Note |
|-----|-------|-----|---------|--------|---|----------|-------------|-----|-------|---------|----------|------|
| R0a | scvi | — | — | golden | 5 | 0.8244 ± 0.0230 | 0.7633 ± 0.0513 | 0.0346 ± 0.0036 | 0.1309 ± 0.0191 | 26s |  | from-scratch control (expect ~0.827) |
| R0b | totalvi | — | — | golden | 5 | 0.9264 ± 0.0246 | 0.8917 ± 0.0475 | 0.0351 ± 0.0047 | 0.0535 ± 0.0138 | 124s | +10.2 pt | from-scratch control (expect ~0.924) |
| R1 | scvi | scvi_eryilmaz_g1 | f0 | golden | 5 | 0.6980 ± 0.0056 | 0.6460 ± 0.0785 | 0.0487 ± 0.0085 | 0.2230 ± 0.0202 | 0s | -12.6 pt |  |
| R2 | scvi | scvi_eryilmaz_g1 | f1 | golden | 5 | 0.6980 ± 0.0056 | 0.6460 ± 0.0785 | 0.0487 ± 0.0085 | 0.2230 ± 0.0202 | 8s | -12.6 pt |  |
| R3 | scvi | scvi_eryilmaz_g1 | f1b | golden | 5 | 0.7037 ± 0.0074 | 0.6511 ± 0.0693 | 0.0440 ± 0.0077 | 0.2180 ± 0.0202 | 8s | -12.1 pt |  |
| R4 | scvi | scvi_eryilmaz_g1 | f2 | golden | 5 | 0.7925 ± 0.0146 | 0.7310 ± 0.0499 | 0.0428 ± 0.0070 | 0.1527 ± 0.0209 | 10s | -3.2 pt |  |
| R5 | scvi | scvi_indonesia_g1 | f2 | golden | 5 | 0.8103 ± 0.0270 | 0.7299 ± 0.0660 | 0.0406 ± 0.0051 | 0.1315 ± 0.0215 | 8s | -1.4 pt | 5' chemistry ablation |
| R6 | scvi | scvi_eryilmaz_g3 | f0 | hao_full | 5 | 0.7326 ± 0.0109 | 0.0000 ± 0.0000 | 0.0265 ± 0.0153 | 0.1265 ± 0.0214 | 4s | -9.2 pt | zero-shot, zero-padded to G3 |
| R7 | scvi | scvi_indonesia_g3 | f0 | hao_full | 5 | 0.7351 ± 0.0133 | 0.0000 ± 0.0000 | 0.0356 ± 0.0202 | 0.1427 ± 0.0215 | 3s | -8.9 pt | zero-shot, zero-padded to G3 |
| R8 | totalvi | totalvi_hao_all | f1 | golden | 5 | 0.8933 ± 0.0140 | 0.8500 ± 0.0488 | 0.0399 ± 0.0072 | 0.0787 ± 0.0076 | 11s | +6.9 pt |  |
| R9 | totalvi | totalvi_hao_all | f2 | golden | 5 | 0.9359 ± 0.0168 | 0.9021 ± 0.0384 | 0.0251 ± 0.0017 | 0.0417 ± 0.0123 | 10s | +11.1 pt |  |
| R10 | totalvi | totalvi_hao_strict | f2 | golden | 5 | 0.9123 ± 0.0223 | 0.8716 ± 0.0369 | 0.0634 ± 0.0030 | 0.0640 ± 0.0150 | 21s | +8.8 pt | per-seed strict 6-donor refs |
| R11 | scvi | scvi_eryilmaz_g3 | f2 | fix_ind | 5 | 0.8323 ± 0.0093 | 0.8609 ± 0.0450 | 0.0456 ± 0.0080 | 0.1465 ± 0.0038 | 32s | +0.8 pt | cross-corpus |
| R12 | scvi | scvi_indonesia_g3 | f2 | fix_ery | 5 | 0.7614 ± 0.0124 | 0.8374 ± 0.0599 | 0.0525 ± 0.0141 | 0.1912 ± 0.0129 | 26s | -6.3 pt | cross-corpus |

**Mechanical criteria verdicts** (rendered by `scripts/transcribe_transfer.py`;
full detail in `docs/TRANSFER_RESULTS.md`): every scVI golden variant (R1–R5)
falls below the R0a anchor, so **no variant clears the +2.0 pt floor** — the
§11.2 negative result (Q1 = "no") stands; gap-closure of the RNA→protein gap =
**−17.2%**. totalVI in-Hao pretrain: R9 (f2) = 0.9359 sits +1.2 pt above the
0.924 anchor.

**The five questions** (per `docs/FINETUNE_PLAN.md` §1 — the narrative is the
researcher's pending judgement):

- **Q1** — Does pretraining scVI on a large external RNA-only corpus improve
  recovery of Hao's protein-defined structure (same task gene space, same split,
  same metrics)?
- **Q2** — How much of the +9.7-pt protein gap can RNA pretraining close?
- **Q3** — Does corpus chemistry matter (Eryilmaz 3'-like vs Indonesia 5')?
- **Q4** — For totalVI (no external ADT exists anywhere): does in-Hao scale
  pretraining (all 161,764 cells) beat from-scratch training on the 2,001-cell
  subset?
- **Q5** — Cross-corpus: does immune structure transfer Eryilmaz ↔ Indonesia
  (the "leave-one-study-out" promise)?

> **Narrative (researcher to write):** the scientific interpretation of the
> table above — negative results as results, the 5'-chemistry ablation (R5), the
> cross-corpus transfer rows (R11/R12), and the totalVI in-Hao pretrain (R8–R10)
> — is the researcher's judgment per `docs/AI_USAGE.md`.

### CAR-T stretch

> **TODO:** relate embedding-derived cell states (e.g., cytotoxic vs exhausted clusters) to clinical response labels.
>
> **Groundwork done (2026-12-14):** the sample→response mapping is extracted from the GEO sample
> characteristics and committed as `data/manifests/car_t_gse151511_samples.csv` (24 samples;
> donor = sample is 1:1; `3mo pet/ct` response CR 9 / PD 13 / PR 1 / NE 1; histology
> DLBCL 16 / tFL 6 / PMBCL 2; paper Deng 2020 *Nat Med* 26(12):1878-1887, PMID 33020644,
> MD Anderson). The 24 curated per-patient h5ads (`data/curated/car_t_gse151511__acNN.h5ad`,
> hg19) were ingested 2026-12-09 from the SHA-locked archive. Remaining stretch work:
> hg19→GRCh38 harmonization + marker audit, embedding, and the response association itself.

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

### Resolved (2026-12-11): `VIAdapter.fit` passed `accelerator="auto"` — scvi silently trained from-scratch rows on CPU

`VIAdapter.fit()` (the from-scratch scVI/totalVI path — rows R0a/R0b) called
`model.train(..., accelerator="cpu" if self.device == "cpu" else "auto")`. On an
MPS machine this passed `"auto"`, and scvi-tools 1.5.3's `_trainrunner` silently
downgraded it to `"cpu"` (UserWarning: "`accelerator` has been automatically set
to `cpu` although 'mps' exists. If you wish to run on mps backend, use explicitly
accelerator='mps'"); Lightning then logged "GPU available but not used" /
"GPU available: True (mps), used: False". So the from-scratch rows trained on CPU
even when the run requested MPS — while `pretrain`/`finetune` (which pass the
device string explicitly) correctly used MPS. The overnight log fingerprint was
clean: 7 "automatically set to `cpu`" downgrades (the `fit()` path) versus 62
"has been set to `mps`" warnings (the explicit-device transfer path).

**Fix:** `fit()` now passes `accelerator=self.device` explicitly, matching
`pretrain`/`finetune` and scvi's own recommendation. The 33 model-adapter tests
(`.venv-ml`) still pass. The in-flight overnight process was unaffected (it
imported the module at startup, before the edit), so the fix applies to future
runs. Note for the transfer record: R0a–R5 are logged `device=cpu` (an earlier
run completed them) while R6+ are `device=mps` — an honest mixed-device record.
CPU-vs-MPS RNG streams differ by design (scvi's warning says so), so cross-device
rows carry a small, expected offset; the row records label the device so
downstream analysis can account for it.

### Resolved (2026-12-11): stale smoke-run seeds contaminated the resumable `transfer.json` means

`results/transfer.json` is the resumable, crash-safe state file for
`scripts/run_transfer.py`: `run_row` skips a seed once `seed_done` sees it recorded
(AGENTS.md "Current state": the overnight run is resumable by re-running the same
command). A prior smoke invocation with `--slice 300` had written **seed 20200208
at 300 cells (231 train / 69 test)** into the seven golden-target rows (R0a, R0b,
R1–R5). The full overnight run (`--slice 0 --seeds 5`) then resumed, saw
`seed_done(20200208) == True`, and **skipped recomputing it** — so the 300-cell
record persisted alongside the correct 2,001-cell records for seeds 20200209–12.

The contamination was real but modest: the stored R0a mean read **0.858 ± 0.067**
(5 seeds) versus the clean 4-seed mean **0.827 ± 0.025** — the single 69-test-cell
seed (F1 = 0.984 on a tiny, easy split) inflated both the mean and the std. Left
unchecked it would have biased every pre-registered §11 criterion, which are
anchored to R0a = 0.827. Root cause: the resumable file is keyed **only by seed**,
with no per-seed `--slice` provenance, so a sliced smoke run and a full run wrote
the same seed slot with incomparable split sizes and the resume logic could not
tell them apart.

**Fix (2026-12-11, two new tools + a re-run):**

- `scripts/fix_stale_seeds.py` — prunes every seed whose split total
  (`n_train + n_test`) differs from its target's expected fixture size, detected
  **data-driven as the per-target mode** (no hardcoded sizes; robust to fixture
  regeneration). It backs up to `results/transfer.json.bak` first, then the
  subsequent full-size re-run (`run_transfer.py --rows R0a,R0b,R1..R5 --seeds 5`)
  recomputes **only the pruned seeds** — `run_row` still skips the seeds that were
  never stale. Pure JSON surgery (stdlib + numpy), runs in the plain `.venv`.
- `scripts/transcribe_transfer.py` — the P5 transcription tool. It re-runs the
  same anomaly detection and **excludes anomalous seeds from every mean**, so this
  class of contamination can never silently reach the WRITUP row table again; the
  all-seed mean is printed alongside the clean mean whenever they differ.

After the fix + re-run, `transfer.json` is clean (0 anomalies) and the anchors are
recovered exactly: **R0a = 0.8244 ± 0.0230**, **R0b = 0.9264 ± 0.0246** (5 seeds
each). Lesson: a resumable state file keyed only by seed is vulnerable to
slice-mixed contamination — either give smoke runs their own `--out` file, or
record `slice` per seed and skip seeds recorded under a different slice. The
transcription tool's mode-based anomaly report is the standing safety net.

### Resolved (2026-12-13): .gitignore traps — the unanchored `models/` rule hid new source; `.venv-ml` leaked into git

Two repo-hygiene bugs found while committing the Geneformer adapter:

1. **The unanchored `models/` ignore rule matched ANY directory named
   `models`** — including `src/scseqfm/models/`. The rule was meant for the
   top-level `models/refs/` artifact directory; gitignore patterns without a
   slash are matched against every path component, so the new
   `src/scseqfm/models/geneformer.py` was silently invisible to `git status`
   (the directory was created by an earlier session and every file in it was
   ignored). Fix: anchor the rule to the repo root (`/models/`). Lesson:
   anchor artifact-directory ignore rules with a leading slash; an unanchored
   rule is a repo-wide name filter, not a path.
2. **`.venv-ml/` was never in `.gitignore`** (only `.venv/` was), and the
   first `git add -A` after the ML environment was created staged 39 venv
   files. Fix: `.venv-ml/` added to `.gitignore` + the 39 files removed from
   the index (`git rm -r --cached`; working tree untouched). Lesson: the
   two-environment policy (AGENTS §3b) needs BOTH venv directories ignored —
   a new environment silently leaks without it.

### Resolved (2026-12-13): the V2-104M checkpoint ships no pooler weights — and unused parameters never move under fine-tuning

Two facts about the Geneformer V2-104M stack, found while pinning the
fine-tune ladder (`tests/test_geneformer_finetune.py`):

1. **The checkpoint has no pooler weights.** Loading the HF snapshot
   (`ctheodoris/Geneformer-V2-104M`) reports `pooler.dense.weight` /
   `pooler.dense.bias` as MISSING → freshly initialized. Harmless for this
   adapter (the mean-pooling path never touches the pooler — `_forward_pool`
   reads `last_hidden_state`, and `BertModel.forward`'s `pooler_output` is
   computed then discarded), but anyone auditing "which weights came from the
   checkpoint" must know the pooler is synthetic here.
2. **AdamW skips gradient-less parameters, so the "full" variant moves 197 of
   199.** The pooler params are trainable (`requires_grad=True` under
   variant="full") but are not in the loss's computation graph → their `.grad`
   stays None → AdamW never touches them (even with `weight_decay > 0`,
   decoupled weight decay is applied inside the grad-present step loop). The
   contract test originally asserted "AdamW updates every trainable parameter
   every step, so full must move all of them" — false for unused params. The
   test now pins the real contract: the unmoved set is **exactly**
   `{pooler.dense.weight, pooler.dense.bias}`; every loss-touched param moves.

### Resolved (2026-12-13): float32 softmax row-sums — test tolerances must be precision-appropriate

`GeneformerAdapter.predict_proba` runs `torch.softmax` in the model's float32
dtype, so the row sums deviate from 1.0 by ~1 float32 eps (1.19e-7; observed
8.9e-08–1.04e-07 on the 4-class tiny fixture). The new tests asserted
`atol=1e-9` — a float64-grade tolerance that is unachievable for a float32
pipeline (and `assert_allclose`'s default `rtol=1e-7` puts the effective
tolerance for values near 1.0 at ~1e-7, right at the float32 eps boundary —
one variant squeaked under, the next failed). Fix: the two probability tests
use `atol=1e-6` (still catches real normalization bugs by orders of
magnitude). Same family as the LAPACK-ULP failure case above: precision-
dependent assertions need precision-appropriate tolerances, never exact-byte
or float64-grade ones on float32 outputs.

### Open (genuine, not yet resolved)

Status-tagged 2026-12-12 (the original template list; two items are now addressed by standing policy and are kept below for the record):

> - ~~**Geneformer tokenization requires rank-encoded inputs; raw counts must be converted before embedding.**~~ **Addressed (2026-12-13):** deterministic rank-encoding port landed (`src/scseqfm/tokenize.py`, bit-identical to the official tokenizer on the golden fixture); the zero-shot embedding row is run (0.818 ± 0.038, table above). The light fine-tune ladder **is run** (2026-12-13, user-launched CPU; G3 = 0.852 ± 0.034 — see §"Geneformer fine-tune ladder G0–G3"); scGPT zero-shot is run (0.749 ± 0.025, 2026-12-14). Remaining: the researcher's narrative for both.
> - **hg19 → GRCh38 harmonization will drop some genes on GSE151511; audit which key markers survive.** (pending — the N-gene audit belongs to the CAR-T stretch analysis; the sample→response mapping is now committed, see below)
> - **totalVI full-corpus (161,764 cells) training time on MPS is unmeasured.** The 2,001-cell from-scratch run took 124 s (R0b); Q4's in-Hao pretrain is the real test. Consider CPU/cloud GPU if the extrapolation is unacceptable. (partially addressed — P0 calibration done 2026-12-10)
> - ~~Rare-cell-type recall is sensitive to split seed; report mean ± std over 5 seeds.~~ **Addressed:** every results table now reports 5-seed mean ± std (seed policy; `scripts/run_evaluation.py --seeds 5`, `run_transfer.py --seeds 5`).
> - **Gated labels are model-derived, not ground truth.** Mixture-model gates misclassify cells in the component overlap region (posterior ≈ 0.5); a whole rare population can be mislabeled if its mixture component is small. Mitigation: report metrics against both the paper's l1/l2 labels and the derived gated labels; run the threshold-sensitivity check (`tests/test_gating.py::test_threshold_sensitivity`). (standing caveat — documented in §"Gating scheme"; not a bug)
> - ~~**GSE151511 sample→donor mapping is not in the matrix files.** The tarball gives one directory per sample (GSM…_acNN); donor grouping and response labels must be joined from GEO sample characteristics. Until that mapping exists, donor-level splitting on the CAR-T data is sample-level only.~~ **Resolved (2026-12-14):** extracted from the GEO sample characteristics (fields `3mo pet/ct` + `histology`) and committed as `data/manifests/car_t_gse151511_samples.csv` — 24 samples, donor = sample is 1:1; response CR 9 / PD 13 / PR 1 / NE 1; histology DLBCL 16 / tFL 6 / PMBCL 2 (paper: Deng 2020 *Nat Med*, PMID 33020644, MD Anderson). Donor-level splitting is now unblocked.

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

## Resolved: Geneformer V2-104M tokenizer — official audit + deterministic port (2026-12-13)

The Geneformer V2-104M tokenizer was audited against the official implementation
and ported deterministically (`src/scseqfm/tokenize.py`). Fidelity is pinned by
committed golden fixtures (`tests/golden/geneformer_tokenization_{input,
expected}.npz`, generated by `scripts/make_gf_golden.py` against the official
source): the port's token sequences are **bit-identical to the official
`tokenize_anndata` output** on the synthetic fixture (23 cells; stable across
numpy 2.0.2 / 2.5.5). Findings about the official implementation (all verified
against the source + runtime):

1. **Not pip-installable.** `pip install geneformer` fails: the package is not
   on PyPI (404), and the GitHub repo `ctheodoris/Geneformer` does not exist
   (404) — the official source mirrors from the **Hugging Face repo**
   `ctheodoris/Geneformer` (its `geneformer/` package directory holds the
   three pickles + `tokenizer.py`). Moreover the package's `__init__.py`
   eagerly loads the pickle dictionaries at import time, so even a source
   checkout cannot be imported unless the dictionary files sit next to it.
   Workaround: exec the official `tokenizer.py` source inside a shim package
   and pass the real dictionary paths (`scripts/make_gf_golden.py`).
2. **pandas ≥2 incompatibility.** The official h5ad path uses pandas-1.x
   positional bracket indexing (`adata.var["ensembl_id_collapsed"][coding_miRNA_loc]`,
   tokenizer.py:544/547) → `KeyError` on pandas ≥2 (label-based). The fidelity
   script applies a documented source transformation (bracket → `.iloc`,
   asserted count = 2). Real-world gotcha for anyone running the official
   tokenizer on a modern stack.
3. **Upstream bug: empty cells crash the default path.** With empty cells
   present and `custom_attr_name_dict=None` (the default), `tokenize_anndata`
   crashes with `AttributeError: 'NoneType' object has no attribute 'items'`
   (the empty-cell metadata cleanup iterates `file_cell_metadata`, which is
   None). Workaround: pass `custom_attr_name_dict` (any existing obs column).
4. **`tokenize_anndata` ignores `special_token`/`model_input_size`.** The h5ad
   path emits RAW rank tokens (no CLS/EOS, no truncation); special tokens +
   cropping happen in `create_dataset` (datasets path: truncate to
   `model_input_size - 2`, CLS at 0, EOS appended). The port mirrors this
   split: `tokenize_matrix` (raw) + `crop_add_special_tokens` (cropping) —
   each independently verifiable.
5. **The official "collapse" decision is set-based, so duplicate ENSG columns
   are NOT summed.** `sum_ensembl_ids` checks `len(set(keys)) == len(set(vals))`
   → for duplicated Ensembl IDs the sets are equal → the "injective" branch
   returns without collapsing → duplicate columns survive the genelist filter →
   duplicate tokens in the sequence. The port replicates this quirk exactly
   (fidelity > intuition); pinned by `tests/test_tokenize.py`.
6. **Dictionary facts (V2-104M, gc104M):** token dictionary 20,275 entries
   (`<pad>`=0, `<mask>`=1, `<cls>`=2, `<eos>`=3; gene IDs start at 4); gene
   medians 42,005 entries (all > 0); Ensembl mapping 173,697 entries
   (ENSG→identity, symbols→ENSG). SHA-256 recorded in
   `data/manifests/reference.lock.yaml` (the pickles stay out of git —
   `data/raw/` is gitignored; the lock file is the reproducibility source of
   truth per policy 3).
7. **Empty-cell semantics:** the official excludes cells via `cell.size == 0`
   — this fires only for all-zero counts with positive `n_counts`. With
   `n_counts=0` → 0/0 → NaN → `NaN != 0` keeps the cell as a full-length
   all-NaN-ranked sequence (tie order platform-dependent). The golden fixture
   pins the exclusion path, not the NaN path.
8. **Task-space coverage:** 189 of the 191 RNA genes in
   `tests/golden/hao_subset_ci.h5ad` are in the V2 vocabulary; the 2 out
   (ENSG00000211898, ENSG00000211899) are dropped by the official genelist
   filter semantics (mirrored by `validate_gene_ids`). All 228 ADT channels
   are out-of-vocab (protein names, not genes) — expected; ADT enters via the
   totalVI/scVI path, not Geneformer tokenization.

Normalization detail: the official divides by an `n_counts` obs column — token
order is invariant to this choice for positive counts (row-wise monotone
scaling cannot change within-row rank order; pinned by test). The port takes
`n_counts` as a parameter (None → row sums); token order is identical either way.

## Resolved: scGPT 0.2.4 stack — MPS mask op, third env, symbol-keyed vocabulary (2026-12-14)

Findings while wiring the scGPT zero-shot row (`src/scseqfm/models/scgpt.py`,
`scripts/run_scgpt_zeroshot.py`, `tests/test_scgpt_adapter.py`):

1. **MPS nested-tensor mask op.** scGPT 0.2.4 + torch 2.3.1 raise
   `NotImplementedError: aten::_nested_tensor_from_mask_left_aligned` on MPS —
   the op is unimplemented for MPS and `torch.nn.TransformerEncoder` calls it
   whenever `src_key_padding_mask` is not None. The official
   `get_batch_cell_embeddings` always passes one (even with zero padding), so
   this is **not** an adapter deviation — the official path fails identically.
   The S0 row runs on CPU (deterministic; matches the Geneformer row).
   `PYTORCH_ENABLE_MPS_FALLBACK=1` is the documented workaround if MPS is ever
   required.
2. **Third environment (user-approved 2026-12-11).** scGPT 0.2.4 (PyPI
   latest) requires scvi-tools<1.0 (the project pins 1.5.3, AGENTS policy 3b)
   and torchtext 0.18.0 (C extension built against the torch 2.3.x ABI;
   raises OSError under torch 2.15). Rather than shim site-packages, scGPT
   gets its own pinned env `.venv-scgpt` (torch 2.3.1 + numpy 2.5.5 +
   scgpt 0.2.4 + torchtext 0.18.0; rationale + pins in
   `requirements-scgtxt.txt`, freeze in `requirements-scgtxt.lock.txt`).
   The env boundary is embeddings only — all evaluation (splits, LogReg,
   metrics) runs through the deterministic core, exactly like the transfer
   matrix. Note: the requirements file initially pinned `numpy<2` but the
   verified env runs numpy 2.5.5 (the pin was over-cautious; corrected to
   `numpy==2.5.5` to match reality).
3. **Symbol-keyed vocabulary.** Unlike Geneformer's ENSG-keyed token dictionary,
   scGPT's `vocab.json` (60,697 entries, symbol-keyed) requires gene symbols —
   the driver maps the 191 task-space Ensembl IDs → symbols via the committed
   fixture `tests/golden/scgpt_task_space_symbols.json` (regenerate:
   `scripts/make_scgpt_symbol_map.py`). Coverage is 191/191 (vs Geneformer's
   189/191); `vocab_coverage` is pure-JSON so it is testable in the 3.9 venv.
4. **Determinism needs BOTH global RNGs.** scGPT's `preprocess._digitize`
   (`side="both"`, the default) breaks quantile-bin-edge ties with
   `np.random.rand`, and `DataCollator`'s `sampling=True` gene subsample uses
   `torch.randperm` — the adapter seeds `np.random.seed` AND
   `torch.manual_seed` before batching (adapter docstring; pinned by test).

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

All DOIs verified against Crossref / Europe PMC / NCBI eutils on 2026-12-12.

**Data sources**

1. Hao Y, Hao S, Andersen-Nissen E, et al. Integrated analysis of multimodal single-cell data. *Cell* 184(13):3573-3587.e29 (2021). doi:10.1016/j.cell.2021.04.048. — the headline multimodal PBMC reference (GSE164378; CELLxGENE `b0cf0afa-ec40-4d65-b570-ed4ceacc6813`); introduces **totalVI**.
2. Eryilmaz G, Yazici YY, Marches R, et al. Dose-dependent IFN programs in myeloid cells after mRNA and adenovirus SARS-CoV-2 vaccination. *JCI Insight* 11(4) (2026). doi:10.1172/jci.insight.199245. — transfer corpus 1 (CELLxGENE `5912a204-1095-4ea1-9ab1-362a638fe5a2`); the `suspension_type: nucleus` curation error documented above.
3. Fachrul M, Sukonthamarn P, Kusuma P, et al. Ancestral and environmental diversity shape the immune landscape in Indonesia. bioRxiv (2026), preprint doi:10.64898/2026.02.15.704933. — transfer corpus 2 (CELLxGENE `cellxgene_indonesia_pbmc`).
4. Deng Q, Han G, Puebla-Osorio N, et al. Characteristics of anti-CD19 CAR T cell infusion products associated with efficacy and toxicity in patients with large B cell lymphomas. *Nat Med* 26(12):1878-1887 (2020). doi:10.1038/s41591-020-1061-7. (PMID 33020644.) — the GSE151511 CAR-T stretch dataset.

**Methods / software**

5. Gayoso A, Lopez R, Xing G, et al. A Python library for probabilistic analysis of single-cell omics data. *Nat Biotechnol* 40(2):163-166 (2022). doi:10.1038/s41587-021-01206-w. — **scvi-tools** (v1.5.3 used here; scVI + totalVI).
6. Theodoris CV, Xiao L, Chopra A, et al. Transfer learning enables predictions in network biology. *Nature* 618(7965):616-624 (2023). doi:10.1038/s41586-023-06139-9. — **Geneformer** (V2-104M zero-shot row run 2026-12-13; fine-tune ladder G0–G3 run 2026-12-13 — G3 = 0.852, the project's best RNA-only macro-F1; tokenizer ported deterministically — see §"Geneformer V2-104M tokenizer").
7. Cui H, Wang C, Maan H, Pang K, Luo F, Duan N, Wang B. scGPT: toward building a foundation model for single-cell multi-omics using generative AI. *Nat Methods* 21(8):1470-1480 (2024). doi:10.1038/s41592-024-02201-0. — **scGPT** (zero-shot row run 2026-12-14; frozen `<cls>` 512-d embeddings bit-identical to the official path — see §"First real results").
8. Domínguez Conde C, Xu C, Jarvis LB, et al. Cross-tissue immune cell analysis reveals tissue-specific features in humans. *Science* 376(6594):eabl5197 (2022). doi:10.1126/science.abl5197. — **CellTypist** (planned baseline; not yet run).