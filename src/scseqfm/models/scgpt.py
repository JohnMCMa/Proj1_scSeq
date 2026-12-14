"""scGPT zero-shot cell embeddings (frozen TransformerModel backbone).

The scGPT counterpart of :mod:`scseqfm.models.geneformer`: a frozen,
pre-trained transformer produces one embedding per cell, and the evaluation
harness fits sklearn logistic regression on top (the S0 zero-shot row of the
foundation-model comparison). The heavy stack (torch + scgpt) is imported
lazily, so ``import scseqfm.models.scgpt`` never fails on a bare machine —
:meth:`ScGPTAdapter.embed` raises :class:`DependencyMissing` with an
actionable message instead.

Interface (mirrors GeneformerAdapter)
------------------------------------
``fit(X=None, y=None, var_names=None, obs_names=None)``
    Interface symmetry: loads the frozen stack and stores ``X``/``var_names``
    so :meth:`embed` can be called argument-free. **Nothing is learned** —
    scGPT zero-shot has no training step (the fine-tune ladder is a Geneformer-
    only experiment; docs/GF_FINETUNE_SPEC.md).
``embed(X=None, var_names=None, obs_names=None) -> (n_cells, 512) float64``
    The frozen backbone's cell embeddings. 1:1 alignment: every input cell
    yields exactly one row, in input order (scGPT never drops cells — unlike
    Geneformer's tokenization, an all-zero cell still gets its ``<cls>`` row).
``vocab_coverage(gene_names) -> (kept, dropped)``
    Pure-JSON vocabulary lookup (no torch required — testable in the 3.9 test
    venv). ``gene_names`` must be gene **symbols**: the scGPT vocabulary
    (``vocab.json``, 60,697 entries) is symbol-keyed, unlike Geneformer's
    ENSG-keyed token dictionary. Drivers mapping Ensembl -> symbol use the
    committed fixture ``tests/golden/scgpt_task_space_symbols.json``
    (regenerate: ``scripts/make_scgpt_symbol_map.py``).

Fidelity to the official inference path
---------------------------------------
:meth:`embed` reproduces ``scgpt.tasks.cell_emb.get_batch_cell_embeddings``
(cell_emb.py, scGPT 0.2.4) step for step: per cell, the non-zero genes become
vocabulary ids with ``<cls>`` prepended and ``pad_value`` (-2) prepended to
the values; ``scgpt.data_collator.DataCollator`` applies rank binning
(``do_binning=True``, 51 bins, first token protected) + padding/truncation
(``max_length``); ``TransformerModel._encode`` runs the frozen backbone; the
``<cls>`` position (index 0) is pooled; rows are L2-normalized. Model
construction mirrors ``embed_data`` (args.json hyperparameters, ``vocab``
passed to the constructor, ``load_pretrained(..., verbose=False)``, ``eval()``
mode — dropout off, so embeddings are deterministic).

Mac-specific deviations (all behavior-neutral)
---------------------------------------------
* **Manual batching instead of ``DataLoader``**: the official path sets
  ``num_workers=min(len(os.sched_getaffinity(0)), batch_size)`` — Linux-only.
  Batches are sliced in-process (order-preserving, same semantics).
* **No ``torch.cuda.amp.autocast``**: CUDA-only; inference runs float32
  throughout (CPU and MPS both support it).
* **``use_fast_transformer=False``**: flash-attn is unavailable on macOS;
  the pure-PyTorch attention path is used (deterministic, no extra deps).
* **Weights loaded on CPU, then ``.to(device)``**: avoids pickling directly
  onto MPS; numerically identical placement.
* **MPS float64**: the final cast happens on CPU (``.cpu().to(float64)`` —
  a combined ``.to(device, dtype)`` raises "Undefined type Double" on MPS;
  same trap as the Geneformer adapter, WRITUP).
* **MPS nested-tensor mask op**: scGPT 0.2.4 + torch 2.3.1 raise
  ``NotImplementedError: aten::_nested_tensor_from_mask_left_aligned`` on
  MPS — the op is unimplemented there and ``torch.nn.TransformerEncoder``
  calls it whenever ``src_key_padding_mask`` is not None (the official
  ``get_batch_cell_embeddings`` always passes one, even with zero padding).
  This affects the official path equally — it is NOT an adapter deviation.
  Use CPU (or ``PYTORCH_ENABLE_MPS_FALLBACK=1``); the S0 row runs on CPU.

Determinism
-----------
Two global RNG states are seeded before batching: ``torch.manual_seed(self.seed)``
(``DataCollator(sampling=True)``'s ``torch.randperm`` gene subsample for cells
longer than ``max_length`` — the golden fixture's cells have <= 191 genes, so
truncation never triggers there; larger corpora do truncate) **and**
``np.random.seed(self.seed)``: scGPT 0.2.4's ``preprocess._digitize``
(``side="both"``, the default) breaks quantile-bin-edge ties with
``np.random.rand``, so rank binning is only reproducible when the NumPy global
RNG is seeded — the official ``get_batch_cell_embeddings`` never seeds it
(WRITUP: "scGPT `_digitize` bin-edge tie-breaks draw from the NumPy global
RNG"). Padding is deterministic; eval mode keeps dropout off.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

from ..config import SEED

__all__ = ["ScGPTAdapter", "DependencyMissing", "DEFAULT_CHECKPOINT"]

_REPO_ROOT = Path(__file__).resolve().parents[3]

#: Locked local checkpoint directory (data/raw is gitignored; source URLs +
#: SHA-256 live in data/manifests/reference.lock.yaml).
DEFAULT_CHECKPOINT = _REPO_ROOT / "data" / "raw" / "scgpt" / "whole-human"

#: Special tokens the official embed_data path guarantees in the vocabulary.
_SPECIAL_TOKENS = ("<pad>", "<cls>", "<eoc>")


class DependencyMissing(RuntimeError):
    """Raised when an adapter needs a package that is not installed."""


def _require_stack():
    try:
        import torch
        from scgpt.data_collator import DataCollator
        from scgpt.model import TransformerModel
        from scgpt.tokenizer import GeneVocab
        from scgpt.utils import load_pretrained
    except ImportError as exc:  # pragma: no cover - depends on env
        raise DependencyMissing(
            "torch + scgpt are required for ScGPTAdapter. Install them into "
            "the scGPT environment (.venv-scgpt): python -m pip install -r "
            "requirements-scgtxt.txt"
        ) from exc
    return torch, TransformerModel, GeneVocab, DataCollator, load_pretrained


class ScGPTAdapter:
    """scGPT zero-shot cell embeddings (frozen TransformerModel backbone).

    Parameters
    ----------
    checkpoint : str, Path, or None
        Model directory containing ``vocab.json`` + ``args.json`` +
        ``best_model.pt`` (the official whole-human checkpoint layout).
        ``None`` -> :data:`DEFAULT_CHECKPOINT`.
    device : str
        ``"cpu"`` (default, deterministic) or ``"mps"``.
    batch_size : int
        Collator/forward batch size for :meth:`embed`.
    max_length : int
        Sequence cap passed to ``DataCollator`` (official default 1200).
        Cells with more expressed genes are gene-sampled down to this cap
        (``sampling=True``, seeded — see the module docstring).
    seed : int
        Project seed (20200208); sets ``torch.manual_seed`` for the
        ``sampling`` randperm. Inference otherwise seed-independent.
    """

    def __init__(self, checkpoint=None, device: str = "cpu",
                 batch_size: int = 64, max_length: int = 1200,
                 seed: int = SEED):
        self.checkpoint = checkpoint
        self.device = device
        self.batch_size = batch_size
        self.max_length = max_length
        self.seed = seed
        self._model = None
        self._torch = None
        self._vocab = None
        self._args = None
        self._X = None
        self._var_names = None
        self._fitted = False

    # -- internals ------------------------------------------------------- #
    def _ensure_stack(self):
        """Import torch/scgpt and lazily load the frozen checkpoint
        (idempotent). Returns the torch module."""
        torch, TransformerModel, GeneVocab, _DataCollator, load_pretrained = (
            _require_stack())
        self._torch = torch
        if self._model is None:
            ckpt = (Path(self.checkpoint) if self.checkpoint is not None
                    else DEFAULT_CHECKPOINT)
            vocab_file = ckpt / "vocab.json"
            args_file = ckpt / "args.json"
            model_file = ckpt / "best_model.pt"
            missing = [p for p in (vocab_file, args_file, model_file)
                       if not p.exists()]
            if missing:
                raise FileNotFoundError(
                    "scGPT checkpoint incomplete (missing: "
                    + ", ".join(str(p) for p in missing)
                    + "). Download the whole-human checkpoint into "
                    + str(ckpt) + " (see data/manifests/"
                    "reference.lock.yaml)."
                )
            with open(args_file) as fh:
                self._args = json.load(fh)
            vocab = GeneVocab.from_file(str(vocab_file))
            for s in _SPECIAL_TOKENS:
                if s not in vocab:
                    vocab.append_token(s)
            self._vocab = vocab
            # Model construction mirrors scgpt.tasks.cell_emb.embed_data.
            model = TransformerModel(
                ntoken=len(vocab),
                d_model=self._args["embsize"],
                nhead=self._args["nheads"],
                d_hid=self._args["d_hid"],
                nlayers=self._args["nlayers"],
                nlayers_cls=self._args["n_layers_cls"],
                n_cls=1,
                vocab=vocab,
                dropout=self._args["dropout"],
                pad_token=self._args["pad_token"],
                pad_value=self._args["pad_value"],
                do_mvc=True,
                do_dab=False,
                use_batch_labels=False,
                domain_spec_batchnorm=False,
                explicit_zero_prob=False,
                use_fast_transformer=False,  # no flash-attn on macOS
                fast_transformer_backend="flash",
                pre_norm=False,
            )
            load_pretrained(model, torch.load(str(model_file),
                                              map_location="cpu"),
                            verbose=False)
            model.to(self.device)
            model.eval()  # dropout off: deterministic embeddings
            self._model = model
        return torch

    def _vocab_ids(self, var_names: Sequence[str]) -> np.ndarray:
        """Per-column vocabulary id; -1 for genes absent from the vocabulary
        (the official ``id_in_vocab`` convention, cell_emb.py)."""
        vocab = self._vocab
        return np.array([vocab[g] if g in vocab else -1 for g in var_names],
                        dtype=np.int64)

    # -- public interface ------------------------------------------------ #
    def fit(self, X=None, y=None, var_names=None, obs_names=None):
        """Load the frozen model + vocabulary (zero-shot: nothing is learned).

        ``X``/``var_names`` are stored so :meth:`embed` can be called without
        arguments (mirrors GeneformerAdapter.fit); ``y`` is accepted for
        interface symmetry and ignored.
        """
        torch = self._ensure_stack()
        torch.manual_seed(self.seed)
        self._X = None if X is None else np.asarray(X, dtype=np.float64)
        self._var_names = (None if var_names is None
                           else [str(v) for v in var_names])
        self._fitted = True
        return self

    def embed(self, X=None, var_names=None, obs_names=None) -> np.ndarray:
        """Return the cell embeddings (n_cells x embsize) float64.

        Reproduces the official ``get_batch_cell_embeddings`` path (see the
        module docstring). OOV genes (symbols absent from the vocabulary) are
        dropped column-wise — the official ``id_in_vocab >= 0`` filter; cells
        are never dropped, so the 1:1 row alignment holds unconditionally.
        """
        if self._model is None:
            raise RuntimeError("ScGPTAdapter.fit() must be called first")
        torch = self._ensure_stack()
        if X is None:
            if self._X is None:
                raise ValueError("embed() requires X (or fit(X=...) must be "
                                 "called)")
            X = self._X
            if var_names is None:
                var_names = self._var_names
        if var_names is None:
            raise ValueError("embed() requires var_names (gene symbols; the "
                             "scGPT vocabulary is symbol-keyed)")
        X = np.asarray(X, dtype=np.float64)
        var_names = [str(v) for v in var_names]
        if X.ndim != 2 or X.shape[1] != len(var_names):
            raise ValueError(
                f"X shape {X.shape} does not match var_names "
                f"({len(var_names)} genes)")

        ids = self._vocab_ids(var_names)
        keep = ids >= 0
        if not keep.any():
            raise ValueError(
                "no input genes are in the scGPT vocabulary — the var_names "
                "must be gene symbols (Ensembl-keyed inputs need the "
                "tests/golden/scgpt_task_space_symbols.json mapping first)")
        counts = X[:, keep]
        gene_ids_col = ids[keep]

        # Per-cell token construction: official Dataset.__getitem__ (cell_emb.py)
        # — non-zero genes -> vocab ids, <cls> prepended, pad_value prepended
        # to the values.
        cls_id = self._vocab["<cls>"]
        pad_value = self._args["pad_value"]
        examples = []
        for i in range(counts.shape[0]):
            row = counts[i]
            nonzero = np.nonzero(row)[0]
            genes = np.insert(gene_ids_col[nonzero], 0, cls_id)
            values = np.insert(row[nonzero], 0, pad_value)
            examples.append({
                "id": i,
                "genes": torch.from_numpy(genes).long(),
                "expressions": torch.from_numpy(values).float(),
            })

        # Official collator config (get_batch_cell_embeddings): rank binning,
        # padding/truncation with gene sampling above max_length.
        collator = self._DataCollator_cls()(
            do_padding=True,
            pad_token_id=self._vocab[self._args["pad_token"]],
            pad_value=pad_value,
            do_mlm=False,
            do_binning=True,
            max_length=self.max_length,
            sampling=True,
            keep_first_n_tokens=1,
        )
        pad_token_id = self._vocab[self._args["pad_token"]]

        # Seed BOTH global RNGs before batching: (1) torch — DataCollator's
        # sampling=True torch.randperm gene subsample for cells longer than
        # max_length; (2) NumPy — scGPT 0.2.4 preprocess._digitize breaks
        # quantile-bin-edge ties with np.random.rand (side="both" default),
        # so rank binning is only reproducible with the NumPy global RNG
        # seeded (the official get_batch_cell_embeddings never seeds it).
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        # float32 throughout (the official path's dtype); the float64 widening
        # happens once at the end, so results are bit-identical to the official
        # get_batch_cell_embeddings. (MPS has no float64: any per-batch
        # .to(device, dtype) would raise "Undefined type Double" — the same
        # trap as the Geneformer adapter.)
        out = np.zeros((counts.shape[0], self._args["embsize"]),
                       dtype=np.float32)
        with torch.no_grad():
            for start in range(0, len(examples), self.batch_size):
                batch = examples[start:start + self.batch_size]
                data = collator(batch)
                gene_t = data["gene"].to(self.device)
                src_key_padding_mask = gene_t.eq(pad_token_id)
                emb = self._model._encode(
                    gene_t,
                    data["expr"].to(self.device),
                    src_key_padding_mask=src_key_padding_mask,
                    batch_labels=None,
                )
                # <cls> position (official cell_embedding_mode="cls")
                emb = emb[:, 0, :].detach().cpu().numpy()
                out[start:start + len(emb)] = emb

        # Official L2 normalization (raw division, full matrix at once).
        out = out / np.linalg.norm(out, axis=1, keepdims=True)
        return out.astype(np.float64)

    def _DataCollator_cls(self):
        _, _, _, DataCollator, _ = _require_stack()
        return DataCollator

    def vocab_coverage(self, gene_names: Sequence[str]) -> Tuple[List[str],
                                                                   List[str]]:
        """Split ``gene_names`` (gene symbols) into (in-vocabulary, OOV).

        Pure-JSON path: no torch/scgpt import, so this works in the bare test
        venv (.venv, Python 3.9) as long as the checkpoint's ``vocab.json``
        exists. Mirrors the official ``id_in_vocab`` membership test.
        """
        ckpt = (Path(self.checkpoint) if self.checkpoint is not None
                else DEFAULT_CHECKPOINT)
        vocab_file = ckpt / "vocab.json"
        if not vocab_file.exists():
            raise FileNotFoundError(
                f"scGPT vocabulary not found: {vocab_file} (download the "
                "whole-human checkpoint; see data/manifests/"
                "reference.lock.yaml)")
        with open(vocab_file) as fh:
            vocab = json.load(fh)
        kept = [str(g) for g in gene_names if str(g) in vocab]
        dropped = [str(g) for g in gene_names if str(g) not in vocab]
        return kept, dropped