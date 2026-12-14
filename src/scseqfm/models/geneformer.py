"""Geneformer V2-104M zero-shot embedding adapter (BERT backbone).

Wraps the frozen Geneformer V2-104M checkpoint (``ctheodoris/Geneformer``;
locked in ``data/manifests/reference.lock.yaml``) behind the project's adapter
interface. This is the foundation-model row of the headline question: how much
protein-defined immune structure does a *pretrained* RNA-only embedding
recover, compared with the from-scratch scVI/totalVI latents?

Interface (mirrors :mod:`scseqfm.models.vi`):
  * ``fit(X=None, y=None, var_names=None, obs_names=None)`` loads the frozen
    model + the committed reference dictionaries. Zero-shot: nothing is trained
    on ``X`` (``y`` is accepted for interface symmetry only).
  * ``embed(X=None, var_names=None, obs_names=None)`` rank-encodes ``X`` with
    the deterministic-core port (:func:`scseqfm.tokenize.tokenize_matrix`),
    forwards through the frozen BERT, and pools per cell -> (n_cells, d).
  * ``predict_proba(X, var_names=None)`` -> (n, K) class probabilities from
    the fine-tuned backbone + head; raises RuntimeError before ``finetune``.
    Columns correspond to ``finetune_classes`` (sorted training labels). The
    G0 frozen-probe row instead uses fit()+embed()+the harness's sklearn
    LogRegClassifier (same convention as VIAdapter).

Tokenization: the adapter consumes RAW COUNTS + ENSG gene IDs and delegates to
``scseqfm.tokenize.tokenize_matrix`` (the verified port of the official
``TranscriptomeTokenizer``; fidelity pinned against official-generated
fixtures). The Geneformer task space for the Hao CI fixture is 189 of its 191
RNA genes: IGHD/IGHM (ENSG00000211898/9) are absent from the V2 vocabulary
and are dropped by the genelist filter — documented, not a bug.

Pooling modes (official ``emb_extractor.get_embs``):
  * ``pooling="mean"`` (default): mean over non-pad tokens per cell — the
    official ``emb_mode="cell"`` embedding. With ``special_tokens=False``
    (default) there are no CLS/EOS tokens, so the mean is over gene tokens
    only; with ``special_tokens=True`` the official cell mode excludes them
    from the average (this adapter's mean path pools over ALL non-pad tokens,
    i.e. including CLS/EOS when present — a deliberate, documented difference;
    use ``pooling="cls"`` for the official CLS-token embedding).
  * ``pooling="cls"``: the ``<cls>`` hidden state (requires
    ``special_tokens=True`` — the official ``create_dataset`` path that
    inserts ``<cls>``/``<eos>`` and crops to ``model_input_size``).

Determinism: CPU is the default device (deterministic); MPS behind
``device="mps"`` is available but is NOT guaranteed bit-deterministic (same
caveat as VIAdapter). The frozen model sits in eval mode for every forward
(BERT has no BatchNorm; dropout is disabled in eval). ``torch.manual_seed``
is set in ``fit`` for symmetry with VIAdapter — inference itself is
seed-independent (the model is frozen).

Fine-tune ladder (docs/GF_FINETUNE_SPEC.md; G0-G3 rows):
  * ``finetune(X, y, var_names=None, variant=..., ...)`` — "head" trains only
    a linear classification head on cached frozen features (G1); "partial"
    unfreezes the last ``n_layers`` transformer layers + head (G2); "full"
    unfreezes everything (G3). After finetune, ``predict_proba`` returns
    (n, K) class probabilities (K = len of the sorted training-label list,
    exposed as :attr:`finetune_classes`); ``embed`` then reflects the
    fine-tuned backbone. The frozen-probe row G0 uses the zero-shot path
    (fit + embed + the harness's sklearn LogReg) unchanged.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

from ..config import SEED
from ..tokenize import (
    PAD_TOKEN,
    crop_add_special_tokens,
    load_gene_dicts,
    tokenize_matrix,
    validate_gene_ids,
)

__all__ = ["GeneformerAdapter", "DependencyMissing", "DEFAULT_CHECKPOINT"]

_REPO_ROOT = Path(__file__).resolve().parents[3]

#: Locked local checkpoint directory (``data/raw`` is gitignored; the source
#: URL + SHA-256 are pinned in ``data/manifests/reference.lock.yaml``).
DEFAULT_CHECKPOINT = _REPO_ROOT / "data" / "raw" / "geneformer" / "Geneformer-V2-104M"


class DependencyMissing(RuntimeError):
    """Raised when an adapter needs a package that is not installed."""


def _require_stack():
    try:
        import torch
        from transformers import AutoModel
    except ImportError as exc:  # pragma: no cover - depends on env
        raise DependencyMissing(
            "torch + transformers are required for GeneformerAdapter. Install "
            "them into the ML environment (.venv-ml): "
            "python -m pip install torch transformers"
        ) from exc
    return torch, AutoModel


class GeneformerAdapter:
    """Geneformer V2-104M zero-shot cell embeddings (frozen BERT backbone).

    Parameters
    ----------
    checkpoint : str, Path, or None
        Model directory (containing ``config.json`` + weights) or an HF hub id.
        ``None`` -> the locked local checkpoint (:data:`DEFAULT_CHECKPOINT`).
    pooling : {"mean", "cls"}
        See the module docstring. ``"cls"`` requires ``special_tokens=True``.
    layer : int
        Index into ``hidden_states`` (``-1`` = last transformer layer, the
        default; ``0`` = token-embedding layer).
    seed : int
        Project seed (20200208); sets ``torch.manual_seed`` in ``fit`` for
        symmetry with VIAdapter. Inference is seed-independent.
    device : str
        ``"cpu"`` (default, deterministic) or ``"mps"``.
    batch_size : int
        Forward batch size for :meth:`embed`.
    max_len : int or None
        With ``special_tokens=True``: the ``model_input_size`` passed to the
        official cropping stage (``None`` -> the model's
        ``max_position_embeddings``). With ``special_tokens=False``: unused
        (raw rank encoding is not cropped; sequences longer than
        ``max_position_embeddings`` raise an actionable error).
    special_tokens : bool
        Apply the official ``create_dataset`` crop/CLS/EOS stage. Default
        ``False`` (raw rank encoding; mean-pooling over gene tokens).
    target_sum : float
        CP10K normalization target (official ``target_sum=10000``).
    reference_dir : path or None
        Directory with the committed reference dictionaries
        (``load_gene_dicts``; ``None`` -> the repo default).
    """

    def __init__(self, checkpoint=None, pooling: str = "mean", layer: int = -1,
                 seed: int = SEED, device: str = "cpu",
                 batch_size: int = 64, max_len: Optional[int] = None,
                 special_tokens: bool = False, target_sum: float = 10_000.0,
                 reference_dir=None):
        if pooling not in ("mean", "cls"):
            raise ValueError("pooling must be 'mean' or 'cls'")
        if pooling == "cls" and not special_tokens:
            raise ValueError(
                "pooling='cls' requires special_tokens=True (the <cls> token "
                "is only inserted by the crop_add_special_tokens stage)"
            )
        self.checkpoint = checkpoint
        self.pooling = pooling
        self.layer = layer
        self.seed = seed
        self.device = device
        self.batch_size = batch_size
        self.max_len = max_len
        self.special_tokens = special_tokens
        self.target_sum = target_sum
        self.reference_dir = reference_dir
        self._model = None
        self._torch = None
        self._dicts = None
        self._X = None
        self._var_names = None
        self._fitted = False
        self._head = None
        self._ft_classes = None
        self._ft_variant = None

    #: Valid ``variant`` values for :meth:`finetune` (the G1-G3 ladder;
    #: docs/GF_FINETUNE_SPEC.md §3). "head" = frozen backbone + trained head
    #: (G1); "partial" = last ``n_layers`` transformer layers + head (G2);
    #: "full" = everything (G3). The G0 frozen probe is not a variant — it is
    #: the zero-shot path (fit + embed + sklearn LogReg) itself.
    FINETUNE_VARIANTS = ("head", "partial", "full")

    @property
    def finetune_classes(self) -> Optional[List[str]]:
        """Sorted training-label list of the last :meth:`finetune` (None before).

        ``predict_proba`` columns correspond to this list in order; pass it as
        ``classes`` to the evaluation harness so test-only labels are scored as
        guaranteed misses (the project's abstention-as-error convention).
        """
        return self._ft_classes

    # -- internals ------------------------------------------------------- #
    def _ensure_stack(self):
        """Import torch/transformers and lazily load the frozen checkpoint +
        reference dictionaries (idempotent). Returns the torch module."""
        torch, AutoModel = _require_stack()
        self._torch = torch
        if self._model is None:
            ckpt = self.checkpoint if self.checkpoint is not None else DEFAULT_CHECKPOINT
            # MPS: torch's SDPA backend raises NotImplementedError on attention
            # dropout ("scaled_dot_product_attention for MPS does not support
            # dropout") — the G2/G3 train-mode forwards need dropout, so MPS
            # must use the eager attention path. CPU keeps the default (SDPA),
            # which supports dropout and matches the committed 0.818 zero-shot
            # row's kernel. (WRITUP failure case, 2026-12-13 calibration.)
            attn = "eager" if str(self.device).startswith("mps") else None
            self._model = AutoModel.from_pretrained(
                str(ckpt), attn_implementation=attn
            ).to(self.device)
            self._model.eval()
        if self._dicts is None:
            self._dicts = load_gene_dicts(self.reference_dir)
        return torch

    def _tokenize_rows(self, X, var_names) -> List[np.ndarray]:
        """Raw rank encoding -> per-cell int64 token sequences (no CLS/EOS
        unless ``special_tokens=True``). Raises when tokenization drops cells
        (empty / zero-count rows): the evaluation rows require 1:1 alignment
        between input cells and output rows, so a drop is a hard error, never
        a silent row shift."""
        if var_names is None:
            raise ValueError(
                "var_names (gene IDs per column) is required: the Geneformer "
                "token dictionary is ENSG-keyed"
            )
        X = np.asarray(X, dtype=np.float64)
        sequences, kept_idx = tokenize_matrix(
            X, var_names,
            token_dict=self._dicts["token"],
            gene_median=self._dicts["median"],
            mapping_dict=self._dicts["mapping"],
            target_sum=self.target_sum,
        )
        if len(kept_idx) != X.shape[0]:
            raise RuntimeError(
                f"{X.shape[0] - len(kept_idx)} of {X.shape[0]} input cells were "
                "dropped by tokenization (empty / zero-count rows are excluded "
                "by official semantics). The evaluation row requires 1:1 "
                "alignment between input cells and embedding rows — remove "
                "empty cells from the input first."
            )
        if self.special_tokens:
            size = self.max_len if self.max_len is not None else int(
                self._model.config.max_position_embeddings)
            sequences = crop_add_special_tokens(
                sequences, size,
                cls_token=int(self._dicts["token"]["<cls>"]),
                eos_token=int(self._dicts["token"]["<eos>"]),
            )
        else:
            max_pos = int(self._model.config.max_position_embeddings)
            longest = max((len(s) for s in sequences), default=0)
            if longest > max_pos:
                raise ValueError(
                    f"longest token sequence ({longest}) exceeds the model's "
                    f"max_position_embeddings ({max_pos}); reduce the gene "
                    "space or use special_tokens=True/max_len to crop"
                )
        return sequences

    def _pad_batch(self, batch: List[np.ndarray]):
        """Left-pad-free right-pad a list of variable-length int64 sequences
        into (input_ids, attention_mask) tensors on ``self.device``."""
        torch = self._torch
        width = max(len(s) for s in batch)
        ids = np.zeros((len(batch), width), dtype=np.int64)
        for i, s in enumerate(batch):
            ids[i, : len(s)] = s
        input_ids = torch.from_numpy(ids).to(self.device)
        pad_id = int(self._dicts["token"][PAD_TOKEN])
        attn = (input_ids != pad_id).long()
        return input_ids, attn

    def _forward_pool(self, input_ids, attn):
        """Backbone forward + per-cell pooling (the embed() embedding path).
        Caller controls the grad context (no_grad for inference/caching)."""
        out = self._model(
            input_ids=input_ids, attention_mask=attn,
            output_hidden_states=(self.layer != -1),
        )
        # layer=-1 -> last transformer layer (= last_hidden_state);
        # other indices -> hidden_states[layer] (0 = token-embedding layer).
        # NB: transformers 5.x defaults output_hidden_states=False, so
        # out.hidden_states is None unless explicitly requested.
        h = out.last_hidden_state if self.layer == -1 else out.hidden_states[self.layer]
        if self.pooling == "cls":
            return h[:, 0, :]
        mask = attn.unsqueeze(-1).to(h.dtype)
        return (h * mask).sum(1) / mask.sum(1).clamp(min=1)

    # -- public interface ------------------------------------------------ #
    def fit(self, X=None, y=None, var_names=None, obs_names=None):
        """Load the frozen model + token dictionaries (zero-shot: no training).

        ``X``/``var_names`` are stored so :meth:`embed` can be called without
        arguments (mirrors VIAdapter.embed() reusing the fitted object);
        nothing is learned from them.
        """
        torch = self._ensure_stack()
        torch.manual_seed(self.seed)
        self._X = None if X is None else np.asarray(X, dtype=np.float64)
        self._var_names = None if var_names is None else [str(v) for v in var_names]
        self._fitted = True
        return self

    def embed(self, X=None, var_names=None, obs_names=None) -> np.ndarray:
        """Return the cell embeddings (n_cells x d) float64.

        Before :meth:`finetune` this is the frozen backbone's embedding (the G0
        frozen-probe row); after it, the *fine-tuned* backbone's embedding
        (documented side effect — the G0-G3 driver uses :meth:`predict_proba`,
        never embed). Eval mode is asserted on every call (dropout off; BERT
        LayerNorm is stateless, so no running-stat drift).

        1:1 alignment guarantee: every input cell yields exactly one row.
        Tokenization drops empty (all-zero / zero-count) cells — the official
        semantics — which would break the harness's index alignment, so a
        dropped cell raises instead of silently shifting rows.
        """
        if self._model is None:
            raise RuntimeError("GeneformerAdapter.fit() must be called first")
        torch = self._ensure_stack()
        if X is None:
            if self._X is None:
                raise ValueError("embed() requires X (or fit(X=...) must be called)")
            X = self._X
            if var_names is None:
                var_names = self._var_names
        self._model.eval()
        sequences = self._tokenize_rows(X, var_names)
        chunks: List[np.ndarray] = []
        for start in range(0, len(sequences), self.batch_size):
            input_ids, attn = self._pad_batch(sequences[start:start + self.batch_size])
            with torch.no_grad():
                emb = self._forward_pool(input_ids, attn)
            # MPS has no float64 at all: move to CPU first, THEN cast (a
            # combined .to(device, dtype) converts on the source device first
            # and raises "Undefined type Double" on MPS).
            chunks.append(emb.detach().cpu().to(torch.float64).numpy())
        return np.concatenate(chunks, axis=0)

    def predict_proba(self, X, var_names=None, obs_names=None) -> np.ndarray:
        """(n_cells, K) class probabilities from the fine-tuned backbone + head.

        Raises RuntimeError before :meth:`finetune` (the G1-G3 contract; the G0
        frozen-probe row uses fit()+embed()+the harness's sklearn LogReg
        instead). Columns correspond to :attr:`finetune_classes` (the sorted
        distinct training labels) in order; the evaluation harness must be
        given ``classes=adapter.finetune_classes`` so test-only labels are
        scored as guaranteed misses (abstention-as-error convention).

        1:1 alignment guarantee as :meth:`embed` (dropped cells raise).
        """
        if self._head is None or self._ft_classes is None:
            raise RuntimeError(
                "predict_proba requires finetune() first (variant 'head'/"
                "'partial'/'full'); the G0 frozen-probe row uses fit() + "
                "embed() + LogReg"
            )
        torch = self._ensure_stack()
        if var_names is None:
            var_names = self._var_names
        self._model.eval()
        sequences = self._tokenize_rows(X, var_names)
        chunks: List[np.ndarray] = []
        for start in range(0, len(sequences), self.batch_size):
            input_ids, attn = self._pad_batch(sequences[start:start + self.batch_size])
            with torch.no_grad():
                feats = self._forward_pool(input_ids, attn)
            chunks.append(self._head(feats))
        logits = torch.cat(chunks, dim=0)
        probs = torch.softmax(logits, dim=1)
        # MPS has no float64: move to CPU first, THEN cast (see embed()).
        return probs.detach().cpu().to(torch.float64).numpy()

    def finetune(self, X, y, var_names=None, *, variant: str = "head",
                 n_layers: int = 4, epochs: int = 10, lr: Optional[float] = None,
                 weight_decay: float = 0.01, batch_size: int = 32,
                 seed: Optional[int] = None):
        """Light fine-tune of the frozen backbone on labelled cells (G1-G3).

        The ladder (docs/GF_FINETUNE_SPEC.md §3):

        * ``variant="head"`` (G1): the backbone stays frozen and in **eval**
          mode; its mean-pooled features are computed once per call (no_grad)
          and cached, and only a linear head (d -> K) is trained on them.
          Mathematically identical to training a head on a frozen backbone,
          and makes the G1 ~= G0 control exact-up-to-optimizer rather than
          dropout-noised. Default lr 1e-3.
        * ``variant="partial"`` (G2): the last ``n_layers`` transformer
          layers + the head are trainable; the rest of the backbone is frozen.
          The backbone runs in **train** mode (dropout active on the trainable
          layers). Default lr 3e-5.
        * ``variant="full"`` (G3): every backbone parameter + the head is
          trainable, backbone in train mode. Default lr 3e-5.

        Shared recipe (no search — single config per spec): AdamW,
        ``weight_decay=0.01``, ``epochs=10``, ``batch_size=32``, per-epoch
        seeded shuffle of the training cells (``torch.Generator().manual_seed``).
        ``seed=None`` -> the adapter's seed (project default 20200208).
        Label columns are the sorted distinct training labels; the order is
        exposed as :attr:`finetune_classes`.

        Side effect: after a "partial"/"full" finetune, :meth:`embed` returns
        the *fine-tuned* backbone's embeddings (eval mode re-asserted). The
        driver uses :meth:`predict_proba`, never embed.
        """
        # validate BEFORE loading the checkpoint (cheap-fail contract tests)
        seed = self.seed if seed is None else int(seed)
        if variant not in self.FINETUNE_VARIANTS:
            raise ValueError(
                f"variant must be one of {self.FINETUNE_VARIANTS} (got {variant!r})")
        if y is None:
            raise ValueError("finetune() requires labels y")
        if variant == "partial" and int(n_layers) < 1:
            raise ValueError("n_layers must be >= 1 for variant='partial'")
        if int(epochs) < 1:
            raise ValueError("epochs must be >= 1")
        if int(batch_size) < 1:
            raise ValueError("batch_size must be >= 1")

        torch = self._ensure_stack()
        torch.manual_seed(seed)
        model = self._model

        # label encoding: columns = sorted distinct training labels
        classes = sorted(set(str(v) for v in y))
        col_of = {c: i for i, c in enumerate(classes)}
        y_codes = np.array([col_of[str(v)] for v in y], dtype=np.int64)
        self._ft_classes = classes
        self._ft_variant = variant

        # freeze ladder
        for p in model.parameters():
            p.requires_grad_(False)
        if variant == "full":
            for p in model.parameters():
                p.requires_grad_(True)
        elif variant == "partial":
            layers = getattr(getattr(model, "encoder", None), "layer", None)
            if layers is None:
                raise RuntimeError(
                    "variant='partial' expects a BERT-style encoder.layer "
                    "ModuleList backbone")
            for lyr in list(layers)[-int(n_layers):]:
                lyr.requires_grad_(True)

        # G1 keeps the backbone in eval (dropout off -> the cached frozen
        # features are deterministic); G2/G3 run it in train mode (dropout
        # active), per spec §3.
        model.eval() if variant == "head" else model.train()

        d = int(model.config.hidden_size)
        head = torch.nn.Linear(d, len(classes)).to(self.device)
        lr_eff = float(lr) if lr is not None else (1e-3 if variant == "head" else 3e-5)
        params = [p for p in model.parameters() if p.requires_grad] + list(head.parameters())
        opt = torch.optim.AdamW(params, lr=lr_eff, weight_decay=float(weight_decay))

        sequences = self._tokenize_rows(X, var_names)
        n = len(sequences)
        y_t = torch.from_numpy(y_codes).to(self.device)
        gen = torch.Generator().manual_seed(seed)

        # G1 caches the frozen features once (one eval-mode forward pass);
        # G2/G3 recompute them per step (the backbone is updating).
        cached = None
        if variant == "head":
            feats_chunks = []
            for start in range(0, n, int(batch_size)):
                input_ids, attn = self._pad_batch(sequences[start:start + int(batch_size)])
                with torch.no_grad():
                    feats_chunks.append(self._forward_pool(input_ids, attn))
            cached = torch.cat(feats_chunks, dim=0)

        for _ in range(int(epochs)):
            perm = torch.randperm(n, generator=gen)
            for start in range(0, n, int(batch_size)):
                bidx = perm[start:start + int(batch_size)]
                if cached is not None:
                    feats = cached[bidx]
                else:
                    seqs_b = [sequences[int(i)] for i in bidx.tolist()]
                    input_ids, attn = self._pad_batch(seqs_b)
                    feats = self._forward_pool(input_ids, attn)
                logits = head(feats)
                loss = torch.nn.functional.cross_entropy(logits, y_t[bidx])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()

        model.eval()  # version-proof: inference is always eval mode
        self._head = head
        return self

    def vocab_coverage(self, gene_ids: Sequence[str]) -> Tuple[List[str], List[str]]:
        """Split ``gene_ids`` into (in-vocabulary, out-of-vocabulary) lists.

        Pure dictionary lookup (no torch): usable before :meth:`fit`. Reports
        the Geneformer task space (e.g. the Hao CI fixture: 189 in vocab, 2
        out — IGHD/IGHM).
        """
        if self._dicts is None:
            self._dicts = load_gene_dicts(self.reference_dir)
        return validate_gene_ids(gene_ids, token_dict=self._dicts["token"])