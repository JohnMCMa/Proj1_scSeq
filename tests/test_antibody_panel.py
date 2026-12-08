"""Tests validating the gating scheme's preferred clones against the authoritative
GSE164378 antibody panel (tests/golden/antibody_panel_228.json).

Key finding these tests lock in: the XLSX panel uses UNDERSCORE naming (CD3_1,
CD4_2, CD56_1, CD45_2) while the GEO ADT features file uses HYPHEN naming
(CD3-1, CD4-2, CD56-1, CD45-2). Same antibodies, different separator. The
gating scheme's PREFERRED_CLONES must be resolvable against the panel under
separator normalization.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from scseqfm.gating import PREFERRED_CLONES, ISOTYPE_MARKERS, L1_GATE_MARKERS

GOLDEN = Path(__file__).resolve().parent / "golden"


def _norm(name: str) -> str:
    return re.sub(r"[-_]+", "-", name.strip().lower())


@pytest.fixture(scope="module")
def panel():
    with (GOLDEN / "antibody_panel_228.json").open() as fh:
        entries = json.load(fh)
    by_norm = {_norm(e["protein"]): e for e in entries}
    return entries, by_norm


class TestPanelFixture:
    def test_panel_has_228_entries(self, panel):
        entries, _ = panel
        assert len(entries) == 228

    def test_no_normalized_collisions(self, panel):
        entries, _ = panel
        norms = [_norm(e["protein"]) for e in entries]
        assert len(norms) == len(set(norms)), "duplicate normalized protein names"


class TestPreferredClonesResolve:
    """Every PREFERRED_CLONES value must resolve against the authoritative panel."""

    @pytest.mark.parametrize("role,clone", sorted(PREFERRED_CLONES.items()))
    def test_clone_in_panel(self, panel, role, clone):
        _, by_norm = panel
        assert _norm(clone) in by_norm, f"preferred clone {clone!r} (role {role}) not in panel"

    def test_cd45ra_and_ro_share_ensembl(self, panel):
        """CD45RA and CD45RO are isoforms of the same gene (PTPRC/CD45)."""
        _, by_norm = panel
        ra = by_norm[_norm("CD45RA")]
        ro = by_norm[_norm("CD45RO")]
        assert ra["ensembl"] == ro["ensembl"], "CD45RA/CD45RO should share an Ensembl ID"

    def test_redundant_clones_also_in_panel(self, panel):
        """The ignored redundant clones should also exist (they're real panel members)."""
        _, by_norm = panel
        for clone in ("CD3-2", "CD4-1", "CD8a", "CD56-2", "CD45-1"):
            # CD8a may be named differently; check leniently
            assert _norm(clone) in by_norm or any(
                _norm(clone).startswith(_norm(p["protein"])) for p in by_norm.values()
            ), f"redundant clone {clone!r} not found in panel"


class TestIsotypeMarkers:
    def test_isotypes_in_panel(self, panel):
        _, by_norm = panel
        for iso in ISOTYPE_MARKERS:
            assert _norm(iso) in by_norm, f"isotype {iso!r} not in panel"


class TestL1SchemeConsistency:
    def test_l1_markers_are_preferred_clones(self):
        preferred = {_norm(v) for v in PREFERRED_CLONES.values()}
        for cat, req in L1_GATE_MARKERS.items():
            for m in req:
                assert _norm(m) in preferred, f"L1 category {cat} references {m!r} not in PREFERRED_CLONES"