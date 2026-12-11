"""Golden regression test for ``align_gene_space`` (the pure gene-space
alignment record behind the transfer API, ``src/scseqfm/models/vi.py``).

Pure function — no torch/scvi — so this runs in the 3.9 test venv (``.venv``)
and the CI matrix, not just the ML environment. Per AGENTS §2 the committed
fixture is the regression baseline: if the alignment semantics change, this
test fails. Float comparisons use tolerance (AGENTS §2, no exact-byte floats).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from scseqfm.models.vi import align_gene_space

GOLDEN = Path(__file__).parent / "golden" / "gene_space_fixture.json"
_FIXTURE = json.loads(GOLDEN.read_text())
CASES = _FIXTURE["cases"]


@pytest.fixture(scope="module")
def fixture() -> dict:
    return _FIXTURE


def test_fixture_covers_all_semantics(fixture):
    """The fixture must pin the cases that gate the design (plan §3)."""
    names = {c["name"] for c in fixture["cases"]}
    assert {
        "identical",
        "query_strict_subset_of_reference",
        "query_superset_reordered",
        "reordered_but_same_set",
        "non_string_ids",
        "zero_overlap_raises",
    } <= names


@pytest.mark.parametrize("case", CASES, ids=[c["name"] for c in CASES])
def test_align_gene_space_matches_golden(case):
    if case.get("expected_error"):
        with pytest.raises(ValueError, match=case["expected_error"]):
            align_gene_space(case["query_names"], case["reference_names"])
        return
    rec = align_gene_space(case["query_names"], case["reference_names"])
    for key, expected in case["expected"].items():
        if isinstance(expected, float):
            np.testing.assert_allclose(rec[key], expected, atol=1e-8, err_msg=case["name"])
        else:
            assert rec[key] == expected, (
                f"case {case['name']}: {key} = {rec[key]!r}, expected {expected!r}"
            )


def test_zero_overlap_message_is_actionable():
    """The error must point at the likely cause (key-space mismatch)."""
    with pytest.raises(ValueError) as exc:
        align_gene_space(["Z1", "Z2"], ["G1", "G2"])
    assert "Ensembl" in str(exc.value)


def test_record_is_deterministic_and_sorted():
    """Gene lists are sorted (JSON-stable) — the record is persisted per row."""
    rec = align_gene_space(["G9", "G1", "G5"], ["G1", "G2", "G3", "G9", "G4"])
    assert rec["zero_padded_genes"] == sorted(rec["zero_padded_genes"])
    assert rec["dropped_query_only_genes"] == sorted(rec["dropped_query_only_genes"])
    rec2 = align_gene_space(["G9", "G1", "G5"], ["G1", "G2", "G3", "G9", "G4"])
    assert rec == rec2
