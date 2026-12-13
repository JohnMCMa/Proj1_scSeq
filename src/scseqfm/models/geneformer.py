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
  * ``predict_proba`` raises NotImplementedError — the evaluation harness fits
    ``LogRegClassifier`` on ``embed()`` output (same convention as VIAdapter).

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

``fine_tune=True`` raises NotImplementedError: the light fine-tune row is
future work (docs/WRITUP.md); this adapter ships the zero-shot path only.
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
    fine_tune : bool
        Not implemented (raises); future row.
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
                 fine_tune: bool = False, seed: int = SEED, device: str = "cpu",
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
        if fine_tune:
            raise NotImplementedError(
                "Geneformer fine-tune is a future row (docs/WRITUP.md); this "
                "adapter ships the zero-shot embedding path only."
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

    # -- public interface ------------------------------------------------ #
    def fit(self, X=None, y=None, var_names=None, obs_names=None):
        """Load the frozen model + token dictionaries (zero-shot: no training).

        ``X``/``var_names`` are stored so :meth:`embed` can be called without
        arguments (mirrors VIAdapter.embed() reusing the fitted object);
        nothing is learned from them.
        """
        torch, AutoModel = _require_stack()
        self._torch = torch
        torch.manual_seed(self.seed)
        ckpt = self.checkpoint if self.checkpoint is not None else DEFAULT_CHECKPOINT
        self._model = AutoModel.from_pretrained(str(ckpt)).to(self.device)
        self._model.eval()
        self._dicts = load_gene_dicts(self.reference_dir)
        self._X = None if X is None else np.asarray(X, dtype=np.float64)
        self._var_names = None if var_names is None else [str(v) for v in var_names]
        self._fitted = True
        return self

    def embed(self, X=None, var_names=None, obs_names=None) -> np.ndarray:
        """Return the zero-shot cell embeddings (n_cells x d) float64.

        1:1 alignment guarantee: every input cell yields exactly one row.
        Tokenization drops empty (all-zero / zero-count) cells — the official
        semantics — which would break the harness's index alignment, so a
        dropped cell raises instead of silently shifting rows.
        """
        if self._model is None:
            raise RuntimeError("GeneformerAdapter.fit() must be called first")
        torch = self._torch
        if X is None:
            if self._X is None:
                raise ValueError("embed() requires X (or fit(X=...) must be called)")
            X = self._X
            if var_names is None:
                var_names = self._var_names
        X = np.asarray(X, dtype=np.float64)
        if var_names is None:
            raise ValueError(
                "var_names (gene IDs per column) is required: the Geneformer "
                "token dictionary is ENSG-keyed"
            )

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

        pad_id = int(self._dicts["token"][PAD_TOKEN])
        n = len(sequences)
        chunks: List[np.ndarray] = []
        for start in range(0, n, self.batch_size):
            batch = sequences[start:start + self.batch_size]
            width = max(len(s) for s in batch)
            ids = np.zeros((len(batch), width), dtype=np.int64)
            for i, s in enumerate(batch):
                ids[i, : len(s)] = s
            input_ids = torch.from_numpy(ids).to(self.device)
            attn = (input_ids != pad_id).long()
            with torch.no_grad():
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
                emb = h[:, 0, :]
            else:
                mask = attn.unsqueeze(-1).to(h.dtype)
                emb = (h * mask).sum(1) / mask.sum(1).clamp(min=1)
            chunks.append(emb.detach().to(torch.float64).cpu().numpy())
        return np.concatenate(chunks, axis=0)

    def predict_proba(self, X, var_names=None, obs_names=None):
        raise NotImplementedError(
            "predict_proba requires labels; use the evaluation harness which "
            "fits LogRegClassifier on embed() output with the label vector "
            "(same convention as VIAdapter)"
        )

    def vocab_coverage(self, gene_ids: Sequence[str]) -> Tuple[List[str], List[str]]:
        """Split ``gene_ids`` into (in-vocabulary, out-of-vocabulary) lists.

        Pure dictionary lookup (no torch): usable before :meth:`fit`. Reports
        the Geneformer task space (e.g. the Hao CI fixture: 189 in vocab, 2
        out — IGHD/IGHM).
        """
        if self._dicts is None:
            self._dicts = load_gene_dicts(self.reference_dir)
        return validate_gene_ids(gene_ids, token_dict=self._dicts["token"])