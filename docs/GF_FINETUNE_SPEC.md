# Geneformer light fine-tune ladder — spec v1 (2026-12-13)

Status: **v1.2 — calibration done + execution done (2026-12-13, user-launched CPU); results transcribed in WRITUP §"Geneformer fine-tune ladder G0–G3".**
This spec answers the
project's headline question for the foundation-model arm: how much
protein-defined immune structure does a *lightly fine-tuned* RNA-only
foundation model recover, compared with the from-scratch scVI/totalVI anchors?

It is the Geneformer counterpart of `docs/FINETUNE_PLAN.md` (which covers the
scVI/totalVI transfer rows R0–R12 and lists foundation models as non-goals —
this document is that non-goal, specified). Row naming follows the transfer
plan's style: **G0–G3**.

## 1. Anchors (do not re-derive)

All from the 5-seed golden-subset donor-held-out harness
(`scripts/run_evaluation.py`, seeds 20200208–20200212,
`donor_split(test_fraction=0.2)` → donor-held-out; the test side varies by
seed — 436–648 cells; `results/eval_subset.json`):

| Row | Model | Modality | Macro-F1 | Rare recall | ECE | Brier |
|-----|-------|----------|----------|-------------|-----|-------|
| G0 | Geneformer V2-104M zero-shot + LogReg | RNA | 0.818 ± 0.038 | 0.760 ± 0.084 | 0.056 ± 0.011 | 0.131 ± 0.021 |
| R0a | scVI latent + LogReg | RNA | 0.827 ± 0.023 | 0.769 ± 0.057 | 0.033 ± 0.006 | 0.130 ± 0.018 |
| R0b | totalVI latent + LogReg | RNA+ADT | 0.924 ± 0.027 | 0.887 ± 0.047 | 0.035 ± 0.005 | 0.054 ± 0.015 |

G0 is **not a new row to run blind**: it is the committed zero-shot harness row
(2026-12-13). The driver re-computes it per seed for a self-contained
`results/gf_finetune.json`; the recompute must reproduce 0.818 ± 0.038 (a
mismatch is a harness bug, investigated before any G-row is trusted).

## 2. Rows (the ladder)

The ladder is **single-variable**: every row uses the same tokenization,
splits, labels, and metrics as G0; the only thing that changes down the ladder
is *which backbone parameters are trainable*.

| Row | Variant | Trainable | Readout | Question |
|-----|---------|-----------|---------|----------|
| G0 | frozen probe | none (backbone frozen, eval mode) | sklearn LogReg on mean-pooled latents | baseline (committed: 0.818) |
| G1 | `head` | linear head only (768→K) | head softmax probabilities | machinery control: does the fine-tune machinery itself change results when the backbone cannot? |
| G2 | `partial` | last k=4 transformer layers + head | head probabilities | does partial backbone adaptation help? |
| G3 | `full` | all backbone layers + head | head probabilities | does full adaptation help? |

**G1 is the procedural control** — the exact role F1 played in the scVI ladder
(AGENTS "do not re-derive": F1 ≡ F0 there because the z path cannot move; here
G1 *can* differ from G0 only through head training, so a large G1−G0 gap is a
**machinery bug**, not a finding). Expect G1 ≈ G0 within optimizer/regularizer
differences (sklearn L2 LogReg vs torch AdamW head on the *same frozen
features*).

### 2.1 Tokenization / input layout (all rows)

- Raw rank encoding via `scseqfm.tokenize.tokenize_matrix` (the verified
  official port): CP10K + gene-median scaling, per-cell `argsort(-values)`
  over detected genes. Task space = the fixture's 191 RNA genes, of which
  **189 are in the V2 vocabulary** (IGHD/IGHM dropped by the genelist filter —
  documented official semantics, not a bug).
- **No CLS/EOS, mean-pooled over gene tokens** (`special_tokens=False`,
  `pooling="cls"` forbidden on this path): identical to the G0 zero-shot row,
  so the ladder stays single-variable. The official `create_dataset`
  CLS-wrapped layout is a **future variant** (§8 open question), not a ladder
  row — adding it would change two variables at once (layout + freeze).
- Sequences are variable-length per cell (cells detect different gene subsets);
  batches pad to the batch max with `<pad>` (token 0); `attention_mask` =
  `ids != pad_id` (same as `embed()`).

### 2.2 Labels

The author's `celltype.l1` (NOT our gating — no circularity; same convention as
the headline harness). Head output dimension K = number of distinct **training
fold** labels per seed. Test-only labels (a class absent from all train donors)
get the sentinel code in `evaluate_classifier` (guaranteed misses — the
abstention-as-error convention, decision 2026-12-11).

### 2.3 Splits

`donor_split(test_fraction=0.2, seed=SEED+s)` per seed — byte-identical to the
headline harness splits (no donor leakage; the test side varies by seed —
436–648 cells on the golden fixture, because donor sizes vary 172–349 and the
greedy fill targets ≥400 test cells). The driver re-uses `scripts/run_evaluation.py`'s
`donor_split` + `evaluate_classifier` imports so the rows land in the same
table as 0.818 / 0.827 / 0.924 by construction.

## 3. Training recipe (defaults; recorded per row in the output JSON)

Optimizer **AdamW** (`weight_decay` decoupled), cross-entropy loss, fixed epoch
count (**no early stopping** — determinism discipline, AGENTS policy 3b),
per-epoch seeded shuffle of train cells (`torch.Generator().manual_seed(seed)`),
BERT dropout active in train mode for G2/G3 (seeded via `torch.manual_seed`),
`model.eval()` re-asserted before every inference forward (adapter discipline;
BERT LayerNorm is stateless — there is **no** BatchNorm running-stats drift like
the scVI `reduce_lr_on_plateau` failure case).

| Row | epochs | lr | weight decay | batch |
|-----|--------|----|--------------|-------|
| G1 `head` | 10 | 1e-3 | 0.01 | 32 |
| G2 `partial` (k=4) | 10 | 3e-5 | 0.01 | 32 |
| G3 `full` | 10 | 3e-5 | 0.01 | 32 |

G1 trains the head on **cached eval-mode frozen features** (backbone forward
under `no_grad`, once per call): mathematically identical to training the head
against a frozen backbone, and it makes the G1≈G0 control exact-up-to-optimizer
rather than dropout-noised. G2/G3 run the backbone in train mode (dropout
active) with only the unfrozen layers accumulating gradients (`requires_grad_`
False on frozen params → the optimizer never sees them).

Hyperparameters are part of the row definition: the driver records them in the
output JSON config block. Changing a default after G-runs land is a recorded
decision (WRITUP), never a silent re-tune.

## 4. Determinism protocol

- Seed policy: project seed 20200208 (+ s per seed, AGENTS policy 1).
  `torch.manual_seed(seed)` at the top of every `finetune()` call; head init,
  dropout masks, and shuffle permutations all derive from it.
- **CPU is the deterministic default** (same as the zero-shot row: 7.1 s/seed
  embedding). MPS is available behind `device="mps"` but is NOT guaranteed
  bit-deterministic (same caveat as VIAdapter; the driver labels the device in
  the JSON).
- Tests pin: same seed → identical `predict_proba` (CPU); different seed →
  different head; frozen params byte-identical after G1.

## 5. Evaluation protocol

Identical metrics to the headline (macro-F1, rare-type recall, ECE, Brier;
`scseqfm.metrics`), 5 seeds (20200208–20200212), mean ± std. Test-only-label
sentinel handling as in `evaluate_classifier`. The driver's summary prints the
G0 recompute vs the committed 0.818 anchor as a harness sanity check.

## 6. Pre-registered success criteria (goalposts do not move after the run)

Mirroring `FINETUNE_PLAN.md` §11's style and thresholds:

1. **Machinery control:** |G1 − G0| in mean macro-F1 ≤ **0.02**. A larger gap
   means the fine-tune machinery is broken (G1 trains a head on the same frozen
   features G0's LogReg reads) — fix before trusting G2/G3.
2. **"Fine-tune helps"** iff G3 mean macro-F1 ≥ G0 + **0.02** (0.02 = the
   visibility floor used for the scVI ladder; seed σ is 0.038, so this is a
   deliberate visibility floor, not a significance test) **without** rare-type
   recall dropping below **0.70**.
3. **Negative results are results:** if every G-row lands within G0's σ, the
   answer to "does foundation-model fine-tuning close the gap to totalVI?" is
   recorded verbatim as "no", with the G0–G3 spread as evidence.
4. **Gap-closure fraction** reported as (best G-row − 0.818) / (0.924 − 0.818)
   (the Q2 analogue for this arm).
5. **Calibration tripwire:** if any G-row's ECE > **0.11** or Brier > **0.26**
   (≈ 2× the G0 values), flag overfitting (1,565 cells / 104 M params) and
   report the spread verbatim — a calibration blow-up is itself a result about
   fine-tuning small data, not a reason to re-tune silently.

## 7. Compute budget

Calibration done (`scripts/calibrate_gf.py`, 2026-12-13; 300 cells × 191
genes, 10 epochs, both devices; `.venv-ml` torch 2.15.0):

| Row | Variant | CPU s/epoch | MPS s/epoch | Extrapolated row (5 seeds, CPU) |
|---|---|---|---|---|
| G1 | head | 0.124 | 0.082 | 38 s |
| G2 | partial | 3.134 | 0.843 | 818 s (~14 min) |
| G3 | full | 6.316 | 1.335 | 1,648 s (~27 min) |

**Total real-run budget: ~42 min on CPU** (G0 zero-shot ~35 s + the three
rows), i.e. minutes, not hours — the 191-gene token space is ~1/8 of a
3' cell's typical transcriptome length, so every forward is cheap. The MPS
column is recorded for completeness; **the real run uses CPU** (see the
resolved MPS-determinism risk in §9: the `full` variant drifts run-to-run on
MPS, and the pre-registered rule says CPU is the default when calibration
shows drift). Peak RSS: ~1.1 GB (head) / ~2.3 GB (partial) / ~4.3 GB (full)
— all comfortably within the Mac's memory.

**Device decision (pre-registered rule fired):** `scripts/calibrate_gf.py`
measured max |Δprobs| between two same-seed `full` fine-tunes on MPS =
**1.0e-3** (head/partial were bit-identical; the drift is in the all-layer
backward — embedding-gradient atomics on MPS). Per §9's pre-registered rule
("CPU default for the real run if MPS shows run-to-run drift"), the real run
uses `--device cpu`. The driver's `--device auto` resolves to MPS when
available, so the launch command must pass `--device cpu` explicitly.

## 8. Implementation spec

- **`GeneformerAdapter.finetune(X, y, var_names=None, *, variant="head",
  n_layers=4, epochs=10, lr=None, weight_decay=0.01, batch_size=32,
  seed=None)`** → trains per §3, returns self. `variant` ∈ {`head`, `partial`,
  `full`}; `n_layers` = k for `partial` (last k transformer layers). The
  constructor's `fine_tune=True` placeholder (which raised NotImplementedError)
  is **removed** — the method is the API (mirrors `VIAdapter.finetune`).
- **`GeneformerAdapter.predict_proba(X, var_names=None)`** → (n, K)
  probabilities from the fine-tuned backbone + head; raises RuntimeError before
  `finetune()` (same contract as `embed()` before `fit()`). Columns are the
  sorted distinct train-fold labels (`adapter.finetune_classes`).
- After `finetune()`, `embed()` reflects the fine-tuned backbone (documented;
  the driver uses `predict_proba` for G1–G3, never `embed`).
- **`scripts/run_gf_finetune.py`** driver: rows G0–G3, resumable crash-safe
  JSON (`results/gf_finetune.json`, `os.replace` atomic write, per-seed skip,
  `--force`), `--dry-run` (no torch training; runs in the 3.9 test venv),
  `--rows`, `--seeds`, `--device cpu|mps|auto`, `--slice` (smoke), per-seed
  `n_train`/`n_test` recorded (slice-mixed-contamination tripwire, the
  transfer-run lesson). Smoke runs use a separate `--out` file
  (`results/gf_finetune_smoke.json`) — never mix smoke and real seeds in one
  file (the stale-seed contamination failure case, WRITUP).
- **Tests** `tests/test_geneformer_finetune.py` (gated on torch+transformers,
  skipped in `.venv`): freeze semantics (frozen params byte-identical after
  G1; trainable-parameter counts per variant), determinism (same seed →
  identical probabilities; different seed → different), 1:1 alignment guard,
  `predict_proba` before `finetune` raises, class order = sorted train labels.
  `tests/test_geneformer_adapter.py`'s `test_fine_tune_raises` /
  `test_predict_proba_raises` are updated to the new contract.

## 9. Risks / open questions (recorded, not resolved by silent re-tuning)

- **Supervision asymmetry vs the scVI ladder:** G2/G3 fine-tunes are
  *supervised* (CE on the train-fold labels); the R1–R5 scVI fine-tunes are
  *unsupervised* (VAE ELBO on target cells). The comparison "does fine-tuning
  close the gap to totalVI?" is therefore row-level per arm, not a matched
  supervised/unsupervised contrast. An unsupervised MLM-adaptation row for
  Geneformer (the true parallel to the ELBO ladder) is a **future row**, not
  part of G0–G3.
- **Overfitting:** 1,565 train cells vs 104 M params. Mitigations in-recipe
  (weight decay, BERT dropout, fixed 10 epochs); criterion 5 is the tripwire.
- **Class imbalance:** rare types (support ≤ 50) are few per fold; unweighted
  CE first (matches the LogReg rows' treatment); class-weighted CE is a future
  variant if criterion 2/3 come back negative on rare recall.
- **OOV genes:** 189/191 task space (IGHD/IGHM) — identical to G0; no action.
- **MPS determinism — RESOLVED (2026-12-13, calibration):** the pre-registered
  rule fired. `scripts/calibrate_gf.py` measured max |Δprobs| = 1.0e-3 between
  two same-seed `full` fine-tunes on MPS (head/partial bit-identical; the drift
  is the all-layer backward's embedding-gradient atomics). Per the rule, **the
  real run uses `--device cpu`** (the driver's `--device auto` resolves to MPS
  when available, so the flag must be explicit). CPU is also the deterministic
  reference: the pinned tests and the committed 0.818 zero-shot row are CPU.
- **CLS-wrapped layout** (official `create_dataset`): future variant row
  (layout + freeze would change together — out of the single-variable ladder).

## 10. Non-goals

scGPT zero-shot (separate probe), GSE151511 CAR-T stretch, cross-corpus
transfer for Geneformer (the R11/R12-style transfer rows are scVI arms; a
Geneformer transfer row would need its own spec), scGPT/foundation-model
fine-tune beyond this ladder.
