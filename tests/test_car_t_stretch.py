"""Regression tests for the CAR-T stretch driver (``scripts/run_car_t_stretch.py``).

The driver's pure logic — cluster->state annotation, Mann-Whitney + Holm
association, the committed sample->response mapping, and the Ensembl gene-space
resolution — is deterministic and tested here in the 3.9 test venv (no torch).
Tests that read ``data/curated/`` (gitignored) skip in CI.

Design constants pinned here (assistant decision 2026-12-11, recorded in
docs/WRITUP.md "CAR-T stretch"): 1:1 sample=donor (24 patients), response
3-mo PET-CT (CR 9 / PD 13 / PR 1 / NE 1), primary contrast CR vs PD with
PR/NE descriptive-only.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from run_car_t_stretch import (  # noqa: E402
    STATE_PANELS,
    annotate_clusters,
    car_t_ensembl,
    holm_correct,
    load_sample_mapping,
    mannwhitney_report,
)


# --------------------------------------------------------------------------- #
# annotate_clusters: argmax state assignment + abstention floor
# --------------------------------------------------------------------------- #
def test_annotate_clusters_argmax_and_floor():
    """Each cluster takes its argmax panel; top-mean below floor -> 'other'."""
    # columns follow STATE_PANELS order: exhausted, cytotoxic, naive_memory
    pm = np.array([
        [0.50, 0.10, 0.05],  # exhausted
        [0.05, 0.40, 0.10],  # cytotoxic
        [0.02, 0.03, 0.01],  # all below floor -> other
    ])
    assert annotate_clusters(pm, floor=0.1) == ["exhausted", "cytotoxic", "other"]


def test_annotate_clusters_floor_is_strict_below():
    """A cluster exactly AT the floor is called (rule: < floor -> other)."""
    pm = np.array([[0.10, 0.0, 0.0]])
    assert annotate_clusters(pm, floor=0.1) == ["exhausted"]


def test_annotate_clusters_ties_break_by_panel_order():
    """Deterministic tie-break: equal panel means resolve to the first panel."""
    pm = np.array([[0.3, 0.3, 0.3]])
    assert annotate_clusters(pm, floor=0.0) == [list(STATE_PANELS)[0]]


def test_annotate_clusters_rejects_bad_shape():
    with pytest.raises(ValueError):
        annotate_clusters(np.zeros((4, len(STATE_PANELS) - 1)))
    with pytest.raises(ValueError):
        annotate_clusters(np.zeros(len(STATE_PANELS)))  # 1-D


# --------------------------------------------------------------------------- #
# holm_correct: step-down adjustment
# --------------------------------------------------------------------------- #
def test_holm_correct_step_down():
    # sorted p-values [0.01, 0.03, 0.04] -> (3-r)*p: 0.03, 0.06, 0.06
    assert holm_correct([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06]


def test_holm_correct_monotone_and_capped():
    p = [0.5, 0.001, 0.2, 0.9, 0.04]
    adj = holm_correct(p)
    assert all(0.0 <= a <= 1.0 for a in adj)
    # adjusted p is never smaller than the raw p
    assert all(a >= q for a, q in zip(adj, p))
    # ranking preserved: the smallest raw p has the smallest adjusted p
    order_raw = np.argsort(p)
    order_adj = np.argsort(adj)
    assert order_raw[0] == order_adj[0]


def test_holm_correct_single_and_empty():
    assert holm_correct([0.05]) == [0.05]
    assert holm_correct([]) == []


# --------------------------------------------------------------------------- #
# mannwhitney_report: two-sided MWU + rank-biserial
# --------------------------------------------------------------------------- #
def test_mannwhitney_detects_shift_and_signs_correctly():
    rng = np.random.default_rng(20200208)
    x = rng.normal(size=40)          # CR-like
    y = rng.normal(size=40, loc=1.0)  # PD-like: shifted up
    rep = mannwhitney_report(x, y)
    assert rep["p"] < 0.01
    # r = 1 - 2U/(n_x n_y); x tends smaller than y -> r < 0
    assert rep["rank_biserial"] < 0
    assert rep["n_x"] == 40 and rep["n_y"] == 40


def test_mannwhitney_identical_groups_not_significant():
    x = np.arange(20, dtype=float)
    rep = mannwhitney_report(x, x.copy())
    assert rep["p"] == pytest.approx(1.0)


def test_mannwhitney_rejects_empty_group():
    with pytest.raises(ValueError):
        mannwhitney_report(np.zeros(5), np.zeros(0))


# --------------------------------------------------------------------------- #
# load_sample_mapping: the committed sample->response CSV
# --------------------------------------------------------------------------- #
def test_sample_mapping_committed_shape():
    mapping = load_sample_mapping()
    assert len(mapping) == 24
    codes = [m["sample_code"] for m in mapping]
    assert codes == sorted(codes)                      # sorted by code
    assert len(set(codes)) == 24                       # 1:1 sample = donor
    assert codes == [f"ac{i:02d}" for i in range(1, 25)]
    responses = [m["response_3mo_pet_ct"] for m in mapping]
    counts = {r: responses.count(r) for r in ("CR", "PD", "PR", "NE")}
    assert counts == {"CR": 9, "PD": 13, "PR": 1, "NE": 1}
    for m in mapping:
        assert m["gsm"].startswith("GSM")
        assert isinstance(m["histology"], str) and m["histology"]


# --------------------------------------------------------------------------- #
# car_t_ensembl: gene-space resolution (needs data/curated — local only)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(("space", "expected_n"), [
    ("g1", 186),        # of the 191 RNA genes, 186 present in CAR-T var
    ("overlap", 19116),  # CAR-T x Hao-full Ensembl intersection
    ("full", 32740),     # all CAR-T genes
])
def test_car_t_ensembl_space_sizes(space, expected_n):
    if not (ROOT / "data/curated/car_t_gse151511__ac01.h5ad").exists():
        pytest.skip("curated CAR-T data not present (CI)")
    kept, audit = car_t_ensembl(space)
    assert audit["n_kept"] == expected_n
    assert kept == sorted(kept)
    assert len(set(kept)) == len(kept)


def test_car_t_ensembl_overlap_audit_records_missing():
    if not (ROOT / "data/curated/car_t_gse151511__ac01.h5ad").exists():
        pytest.skip("curated CAR-T data not present (CI)")
    if not (ROOT / "data/curated/hao2021_rna_cellxgene.h5ad").exists():
        pytest.skip("curated Hao reference not present (CI)")
    _, audit = car_t_ensembl("overlap")
    assert audit["n_reference"] == 20264
    assert audit["n_intersection"] == 19116
    assert audit["ratio_of_car_t"] == pytest.approx(19116 / 32740, abs=1e-6)
    # the audit lists what the CAR-T hg19 annotation lacks vs the reference
    missing = audit["missing_from_car_t"]
    assert len(missing) == 20264 - 19116
    assert all(m.startswith("ENSG") for m in missing)


def test_car_t_ensembl_rejects_unknown_space():
    with pytest.raises(ValueError):
        car_t_ensembl("bogus")


# --------------------------------------------------------------------------- #
# End-to-end association chain on synthetic latents (needs curated data)
# --------------------------------------------------------------------------- #
def test_cluster_and_associate_chain(tmp_path):
    """Synthetic per-sample latents -> KMeans -> states -> CR-vs-PD assoc.

    Exercises the real association code path (grouping, MWU, Holm, histology
    table) without training any model. Gated on curated data because the
    marker panels are read from the curated h5ads.
    """
    anndata = pytest.importorskip("anndata")
    if not (ROOT / "data/curated/car_t_gse151511__ac01.h5ad").exists():
        pytest.skip("curated CAR-T data not present (CI)")

    from run_car_t_stretch import RunConfig, cluster_and_associate

    mapping = load_sample_mapping()
    # two patients: one CR, one PD (both present in the committed mapping)
    by_response = {}
    for m in mapping:
        by_response.setdefault(m["response_3mo_pet_ct"], []).append(m)
    cr_rec, pd_rec = by_response["CR"][0], by_response["PD"][0]
    samples = [cr_rec["sample_code"], pd_rec["sample_code"]]

    out = tmp_path / "car_t_stretch.json"
    cfg = RunConfig(samples=samples, gene_space="g1", device="cpu",
                    out=out, slice=300, k=2, state_floor=0.1, force=False)

    # synthetic latents at the paths the driver expects: well-separated blobs
    # so KMeans finds the intended structure deterministically
    lat_dir = tmp_path / "car_t_stretch" / "latents"
    lat_dir.mkdir(parents=True)
    rng = np.random.default_rng(20200208)
    for code in samples:
        blob = rng.normal(size=(300, 10))
        blob[:150] += 5.0  # two well-separated halves
        np.save(lat_dir / f"{code}.npy", blob.astype(np.float32))

    state = {"config": None, "embeddings": {}, "clusters": {},
             "patients": {}, "association": None}
    cluster_and_associate(cfg, state, mapping)

    # patient records exist for exactly the two samples, with the right response
    assert set(state["patients"]) == set(samples)
    assert state["patients"][cr_rec["sample_code"]]["response"] == "CR"
    assert state["patients"][pd_rec["sample_code"]]["response"] == "PD"
    # state fractions sum to 1 per patient (up to rounding)
    for rec in state["patients"].values():
        total = sum(rec["state_fractions"].values())
        assert total == pytest.approx(1.0, abs=1e-4)

    assoc = state["association"]
    assert assoc["contrast"] == "CR vs PD"
    assert assoc["n_cr"] == 1 and assoc["n_pd"] == 1
    assert assoc["other_response"] == {"PR": 0, "NE": 0}  # only 2 samples run
    # with n=1 vs n=1 the MWU is degenerate but must not crash; if a test ran,
    # the Holm-adjusted p is recorded and >= the raw p
    for rep in assoc["tests"].values():
        assert rep["p_holm"] >= rep["p"]
    # descriptive histology table exists and covers the two patients
    assert assoc["histology_by_response"]
    assert sum(sum(v.values()) for v in assoc["histology_by_response"].values()) == 2
