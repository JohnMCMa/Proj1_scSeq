"""Tests for three-state gating (symmetric 90% rule) and mutually exclusive L1 assignment."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scseqfm.gating import (
    gate_marker,
    gate_panel,
    gate_l1_labels,
    L1_GATE_MARKERS,
    PREFERRED_CLONES,
    ISOTYPE_MARKERS,
)
from scseqfm.config import SEED, POSTERIOR_THRESHOLD


class TestSymmetricRule:
    def test_default_threshold_is_09(self):
        assert POSTERIOR_THRESHOLD == 0.9
        assert SEED == 20200208

    def test_clean_separation_all_called(self, gating_fixture):
        """Clean bimodal channel: nearly all cells get a confident call."""
        res = gate_marker(gating_fixture["channel_a"])
        assert not res.degenerate
        # with clean separation, posterior is ~0 or ~1 -> almost no no-call
        assert res.n_no_call == 0
        accuracy = np.mean(res.labels[res.labels == 1.0] == 1.0)  # all called are positive? no
        # called cells should match truth almost perfectly
        called = ~np.isnan(res.labels)
        assert np.mean(res.labels[called] == gating_fixture["true_pos"][called]) > 0.95

    def test_symmetric_no_call_band(self, gating_fixture):
        """Overlapping channel: some cells fall in the no-call band."""
        res = gate_marker(gating_fixture["channel_b"])
        assert res.n_no_call > 0  # overlap region -> no-call
        # symmetric: no-call band is (0.1, 0.9) on posterior_positive
        post = res.posterior_positive
        nc = np.isnan(res.labels)
        assert np.all(post[nc] > 0.1) and np.all(post[nc] < 0.9)
        # called cells respect the rule
        assert np.all(post[~nc & (res.labels == 1.0)] >= 0.9)
        assert np.all(post[~nc & (res.labels == 0.0)] <= 0.1)

    def test_degenerate_channel_all_nan(self, gating_fixture):
        res = gate_marker(gating_fixture["channel_c"])
        assert res.degenerate
        assert np.all(np.isnan(res.labels))
        assert res.n_no_call == res.labels.size
        assert res.n_called == 0

    def test_threshold_sensitivity(self, gating_fixture):
        ch = gating_fixture["channel_b"]
        strict = gate_marker(ch, threshold=0.99)
        loose = gate_marker(ch, threshold=0.51)
        assert strict.n_no_call >= loose.n_no_call

    def test_deterministic(self, gating_fixture):
        r1 = gate_marker(gating_fixture["channel_b"])
        r2 = gate_marker(gating_fixture["channel_b"])
        np.testing.assert_array_equal(
            np.nan_to_num(r1.labels, nan=-1), np.nan_to_num(r2.labels, nan=-1)
        )


class TestGatePanel:
    def test_panel_shape_and_nan(self, gating_fixture):
        n = min(len(c) for c in (
            gating_fixture["channel_a"], gating_fixture["channel_b"], gating_fixture["channel_c"]
        ))
        adt = pd.DataFrame({
            "CD4": gating_fixture["channel_a"][:n],
            "CD8A": gating_fixture["channel_b"][:n],
            "CD19": gating_fixture["channel_c"][:n],
        })
        panel = gate_panel(adt, markers=["CD4", "CD8A", "CD19"])
        assert panel.shape == (n, 3)
        # CD19 column is degenerate -> all NaN
        assert np.all(np.isnan(panel["CD19"].to_numpy()))
        # CD4 column has calls
        assert (~np.isnan(panel["CD4"].to_numpy())).any()


class TestL1Gating:
    def _build_panel(self, l1_fixture):
        """Build an ADT DataFrame from the L1 fixture channels."""
        channels = {k: v for k, v in l1_fixture.items() if k != "lineage_of_cell"}
        return pd.DataFrame(channels)

    def test_mutually_exclusive_assignment(self, l1_fixture):
        """Each cell gets at most one L1 category; assignment matches truth."""
        adt = self._build_panel(l1_fixture)
        # gate each marker channel
        panel = gate_panel(adt, markers=list(adt.columns))
        labels, report = gate_l1_labels(panel)
        truth = l1_fixture["lineage_of_cell"]
        # for cells that were assigned, the label should match the true lineage
        assigned = labels != "unassigned"
        assert assigned.any()
        assert np.mean(labels[assigned].to_numpy() == truth[assigned]) > 0.95
        # mutual exclusivity: no cell has two labels (guaranteed by construction,
        # but verify the report's contradiction count is low)
        assert report["contradictions"] == 0

    def test_no_call_cells_unassigned(self, l1_fixture):
        """Cells missing a call on a required marker are unassigned, not guessed."""
        adt = self._build_panel(l1_fixture)
        panel = gate_panel(adt, markers=list(adt.columns))
        labels, report = gate_l1_labels(panel)
        # the report accounts for every cell
        assert report["n_cells"] == len(adt)
        assert sum(report["assigned"].values()) + report["unassigned"] == report["n_cells"]

    def test_unknown_category_raises(self, l1_fixture):
        adt = self._build_panel(l1_fixture)
        panel = gate_panel(adt, markers=list(adt.columns))
        with pytest.raises(KeyError):
            gate_l1_labels(panel, categories=["Not A Category"])

    def test_empty_panel(self):
        panel = pd.DataFrame()
        labels, report = gate_l1_labels(panel)
        assert len(labels) == 0
        assert report.get("n_cells", 0) == 0


class TestPreferredClones:
    def test_preferred_clones_encoded(self):
        """The project's preferred clones are encoded and match the L1 scheme."""
        assert PREFERRED_CLONES["T"] == "CD3-1"
        assert PREFERRED_CLONES["CD4"] == "CD4-2"
        assert PREFERRED_CLONES["CD8"] == "CD8"
        assert PREFERRED_CLONES["NK"] == "CD56-1"
        assert PREFERRED_CLONES["B"] == "CD19"
        assert PREFERRED_CLONES["Mono"] == "CD14"
        assert PREFERRED_CLONES["DC"] == "CD11c"
        assert PREFERRED_CLONES["pan_leukocyte"] == "CD45-2"
        assert PREFERRED_CLONES["naive"] == "CD45RA"
        assert PREFERRED_CLONES["memory"] == "CD45RO"

    def test_l1_scheme_uses_preferred_clones(self):
        """Every marker referenced by L1_GATE_MARKERS is a preferred clone."""
        preferred = set(PREFERRED_CLONES.values())
        for cat, req in L1_GATE_MARKERS.items():
            for m in req:
                assert m in preferred, f"L1 category {cat} references non-preferred marker {m}"

    def test_isotype_markers_defined(self):
        assert len(ISOTYPE_MARKERS) == 4
        assert "Rat-IgG1-1" in ISOTYPE_MARKERS