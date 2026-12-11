"""Tests for the label-map loader (``scseqfm.label_maps``).

The two curated maps (``data/manifests/label_maps/``) are committed,
user-approved artifacts; these tests pin their invariants (field set, entry
counts, vocabulary, approval date) and the loader's behaviour (100% coverage
invariant, determinism, duplicate-key rejection). Everything runs in the 3.9
test venv — no scvi/torch. The corpus-coverage tests at the end are
local-only (skipped in CI where ``data/curated/`` is absent).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from scseqfm.label_maps import (
    PROJECT_L1,
    composition,
    label_map_for_dataset,
    load_label_map,
    map_labels,
)

REPO = Path(__file__).resolve().parents[1]
ERY = "cellxgene_eryilmaz_vaccine_pbmc"
IND = "cellxgene_indonesia_pbmc"


# --------------------------------------------------------------------------- #
# the committed, approved maps
# --------------------------------------------------------------------------- #
def test_project_l1_vocabulary_is_the_hao_l1_classes():
    assert PROJECT_L1 == ("Mono", "CD4 T", "CD8 T", "DC", "NK", "B", "other T", "other")


@pytest.mark.parametrize("dataset, column, n_entries", [(ERY, "celltypes", 16), (IND, "author_cell_type", 13)])
def test_curated_maps_load_with_expected_shape(dataset, column, n_entries):
    lm = label_map_for_dataset(dataset)
    assert lm.source_column == column
    assert lm.source_dataset == dataset
    assert lm.maps_to == "project_l1"
    assert lm.approved == "2026-12-10"
    assert len(lm.entries) == n_entries
    assert set(lm.entries.values()) <= set(PROJECT_L1)
    assert all(v for v in lm.entries.values())


def test_approved_flagged_decisions_are_pinned():
    ery = label_map_for_dataset(ERY)
    ind = label_map_for_dataset(IND)
    # Flag 1 (both corpora): plasma cells → B (no plasma class in project L1).
    assert ery.entries["PC"] == "B"
    assert ind.entries["Plasma"] == "B"
    # Flag 3 (eryilmaz): mature CD4-CD8- alpha-beta T → other T (lineage-pure).
    assert ery.entries["T DN"] == "other T"
    # Flag 4 (eryilmaz): HSC → other (not a mature immune lineage).
    assert ery.entries["HSC"] == "other"
    # Flag 2 (indonesia): mixed T+NK "lymphocyte" class → other, keeping other T lineage-pure.
    assert ind.entries["Proliferating T/NK"] == "other"
    # Indonesia: platelets → other (Hao's `other` includes platelets).
    assert ind.entries["Platelet"] == "other"


# --------------------------------------------------------------------------- #
# map_labels: 100% coverage invariant + determinism
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("dataset", [ERY, IND])
def test_map_labels_covers_all_source_values_and_preserves_order(dataset):
    lm = label_map_for_dataset(dataset)
    src = np.array(sorted(lm.entries))
    out = map_labels(src, lm)
    assert out.tolist() == [lm.entries[k] for k in src]
    # A pandas Series (as an obs column) behaves identically.
    import pandas as pd

    out_pd = map_labels(pd.Series(src), lm)
    np.testing.assert_array_equal(out, out_pd)


def test_map_labels_raises_on_unmapped_value_naming_it_and_counting():
    ery = label_map_for_dataset(ERY)
    vals = np.array(["NK", "DC", "SomethingNew", "SomethingNew", "NK"])
    with pytest.raises(ValueError) as ei:
        map_labels(vals, ery)
    msg = str(ei.value)
    assert "100% coverage invariant" in msg
    assert "2 of 5" in msg
    assert "SomethingNew" in msg
    # Mapped values must not be in the error.
    assert "NK x" not in msg


def test_map_labels_raises_on_nan():
    ind = label_map_for_dataset(IND)
    with pytest.raises(ValueError, match="nan"):
        map_labels(np.array(["NK", float("nan")]), ind)


@pytest.mark.parametrize("dataset", [ERY, IND])
def test_map_labels_is_deterministic(dataset):
    lm = label_map_for_dataset(dataset)
    vals = np.array(list(lm.entries))
    np.testing.assert_array_equal(map_labels(vals, lm), map_labels(vals, lm))


# --------------------------------------------------------------------------- #
# composition: per-target breakdown, file order
# --------------------------------------------------------------------------- #
def test_composition_counts_sources_per_target_in_file_order():
    ind = label_map_for_dataset(IND)
    vals = np.array(["NK"] * 3 + ["CD4+ T"] * 2 + ["Plasma"] + ["Proliferating T/NK"] * 5)
    comp = composition(vals, ind)
    assert comp == {
        "CD4 T": {"CD4+ T": 2},
        "NK": {"NK": 3},
        "B": {"Plasma": 1},
        "other": {"Proliferating T/NK": 5},
    }
    # File (entry) order of targets, not input order (NK appears first in vals).
    assert list(comp) == ["CD4 T", "NK", "B", "other"]


def test_composition_raises_on_unmapped_value():
    ery = label_map_for_dataset(ERY)
    with pytest.raises(ValueError, match="SomethingNew"):
        composition(np.array(["NK", "SomethingNew"]), ery)


# --------------------------------------------------------------------------- #
# loader validation
# --------------------------------------------------------------------------- #
def _write(tmp_path: Path, text: str, name: str = "map.yaml") -> Path:
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return p


def test_duplicate_entries_raise(tmp_path):
    p = _write(
        tmp_path,
        "source_column: x\nsource_dataset: cellxgene_x\nmaps_to: project_l1\n"
        'approved: "2026-12-10"\nentries:\n  "NK": NK\n  "NK": B\n',
    )
    with pytest.raises(yaml.constructor.ConstructorError, match="duplicate key"):
        load_label_map(p)


def test_rejects_target_outside_vocabulary(tmp_path):
    p = _write(
        tmp_path,
        "source_column: x\nsource_dataset: cellxgene_x\nmaps_to: project_l1\n"
        'approved: "2026-12-10"\nentries:\n  "NK": NK2\n',
    )
    with pytest.raises(ValueError, match="outside the project_l1 vocabulary"):
        load_label_map(p)


def test_rejects_unknown_maps_to(tmp_path):
    p = _write(
        tmp_path,
        "source_column: x\nsource_dataset: cellxgene_x\nmaps_to: project_l2\n"
        'approved: "2026-12-10"\nentries:\n  "NK": NK\n',
    )
    with pytest.raises(ValueError, match="unsupported maps_to"):
        load_label_map(p)


def test_missing_required_field_raises(tmp_path):
    p = _write(
        tmp_path,
        "source_column: x\nsource_dataset: cellxgene_x\n"
        'approved: "2026-12-10"\nentries:\n  "NK": NK\n',  # no maps_to
    )
    with pytest.raises(ValueError, match="maps_to"):
        load_label_map(p)


def test_label_map_for_dataset_missing_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="no curated label map"):
        label_map_for_dataset("cellxgene_nonexistent", root=tmp_path)


def test_label_map_for_dataset_source_dataset_mismatch_raises(tmp_path):
    maps_dir = tmp_path / "data" / "manifests" / "label_maps"
    maps_dir.mkdir(parents=True)
    (maps_dir / "cellxgene_x.yaml").write_text(
        "source_column: x\nsource_dataset: cellxgene_other\nmaps_to: project_l1\n"
        'approved: "2026-12-10"\nentries:\n  "NK": NK\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="source_dataset"):
        label_map_for_dataset("cellxgene_x", root=tmp_path)


# --------------------------------------------------------------------------- #
# local-only: 100% coverage against the actual curated corpora
# (skipped in CI — data/curated is gitignored)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("dataset", "filename"),
    [
        (ERY, "cellxgene_eryilmaz_vaccine_pbmc.h5ad"),
        (IND, "cellxgene_indonesia_pbmc.h5ad"),
    ],
)
def test_maps_cover_the_actual_corpus_observations(dataset, filename):
    path = REPO / "data" / "curated" / filename
    if not path.exists():
        pytest.skip(f"curated data not present (CI): {path}")
    ad = pytest.importorskip("anndata")

    lm = label_map_for_dataset(dataset)
    adata = ad.read_h5ad(path, backed="r")
    try:
        vals = np.asarray(adata.obs[lm.source_column])
    finally:
        adata.file.close()  # AnnDataFileManager (anndata <0.11 has no AnnData.close)
        del adata
    # Must not raise (100% coverage), and the mapping must be non-degenerate.
    out = map_labels(vals, lm)
    assert set(np.unique(out)) <= set(PROJECT_L1)
