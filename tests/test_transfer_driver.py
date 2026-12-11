"""Vocabulary-boundary tests for the transfer driver (scripts/run_transfer.py).

The 2026-12-11 smoke crash: the driver passed its row-matrix vocabulary
("scvi"/"totalvi" — scvi-tools model class names) straight into
``VIAdapter``, whose contract is ("rna"/"multimodal", validated in
``src/scseqfm/models/vi.py`` __init__). The library tests stayed green
because they use the adapter's own vocabulary; only the driver crossed the
boundary. These tests pin ``MODALITY_OF`` — the single mapping at that
boundary — so no row or reference can reintroduce the mismatch.

No torch/scvi needed: they run in the deterministic 3.9 test venv (and CI).
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))


def test_modality_mapping_covers_every_row_and_reference():
    import run_transfer

    row_models = {r.model for r in run_transfer.ROWS}
    ref_models = {spec["model"] for spec in run_transfer.REFERENCES.values()}
    unmapped = (row_models | ref_models) - set(run_transfer.MODALITY_OF)
    assert not unmapped, f"model vocabulary not covered by MODALITY_OF: {unmapped}"


def test_mapped_modalities_are_accepted_by_vi_adapter():
    import run_transfer
    from scseqfm.models.vi import VIAdapter

    assert set(run_transfer.MODALITY_OF.values()) == {"rna", "multimodal"}
    for modality in run_transfer.MODALITY_OF.values():
        adapter = VIAdapter(modality=modality, n_latent=10)
        assert adapter.modality == modality
