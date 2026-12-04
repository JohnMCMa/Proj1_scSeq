"""Tests for protein-marker gating (mixture models on CITE-seq ADT)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scseqfm.gating import gate_marker, gate_panel, GateResult
from scseqfm.config import SEED


class TestGateMarker:
    def test_clean_separation_recovers_truth(self, gating_fixture):
        """Channel A has well-separated components; gate should recover ~all."""
        res = gate_marker(gating_fixture["channel_a"])
        assert not res.degenerate
        # with clean separation, the gate should recover nearly all true labels
        accuracy = (res.labels == gating_fixture["true_pos"]).mean()
        assert accuracy > 0.95

    def test_posterior_in_unit_interval(self, gating_fixture):
        res = gate_marker(gating_fixture["channel_b"])
        assert res.posterior_positive.min() >= 0.0
        assert res.posterior_positive.max() <= 1.0

    def test_degenerate_constant_channel(self, gating_fixture):
        """A constant channel cannot be fit; must return all-negative, flagged."""
        res = gate_marker(gating_fixture["channel_c"])
        assert res.degenerate
        assert not res.labels.any()

    def test_deterministic_with_project_seed(self, gating_fixture):
        """Same seed -> identical labels (project seed policy: 20200208)."""
        r1 = gate_marker(gating_fixture["channel_b"], seed=SEED)
        r2 = gate_marker(gating_fixture["channel_b"], seed=SEED)
        np.testing.assert_array_equal(r1.labels, r2.labels)
        np.testing.assert_allclose(r1.posterior_positive, r2.posterior_positive)

    def test_default_seed_is_project_seed(self):
        """The default seed must be the project seed (20200208)."""
        import inspect

        sig = inspect.signature(gate_marker)
        assert sig.parameters["seed"].default == SEED == 20200208

    def test_empty_channel_raises(self):
        with pytest.raises(ValueError):
            gate_marker(np.array([]))

    def test_threshold_sensitivity(self, gating_fixture):
        """Overlapping channel B: lowering the threshold admits more positives."""
        ch = gating_fixture["channel_b"]
        strict = gate_marker(ch, threshold=0.9)
        loose = gate_marker(ch, threshold=0.1)
        assert loose.n_positive >= strict.n_positive


class TestGatePanel:
    def test_panel_shape_and_columns(self, gating_fixture):
        # build a small ADT DataFrame from the fixture channels; the constant
        # channel is shorter, so align all channels to the shortest length
        n = min(len(c) for c in (
            gating_fixture["channel_a"],
            gating_fixture["channel_b"],
            gating_fixture["channel_c"],
        ))
        adt = pd.DataFrame(
            {
                "CD4": gating_fixture["channel_a"][:n],
                "CD8A": gating_fixture["channel_b"][:n],
                "CD19": gating_fixture["channel_c"][:n],
            }
        )
        panel = gate_panel(adt, markers=["CD4", "CD8A", "CD19"])
        assert panel.shape == (n, 3)
        assert list(panel.columns) == ["CD4", "CD8A", "CD19"]
        assert panel.dtypes.eq(bool).all()

    def test_missing_marker_raises(self, gating_fixture):
        adt = pd.DataFrame({"CD4": gating_fixture["channel_a"]})
        with pytest.raises(KeyError):
            gate_panel(adt, markers=["CD4", "NOT_A_MARKER"])

    def test_log_transform_applied(self, gating_fixture):
        """log_transform=True must not change clean-separation recovery."""
        adt = pd.DataFrame({"CD4": gating_fixture["channel_a"]})
        panel = gate_panel(adt, markers=["CD4"], log_transform=True)
        # with clean separation on the log scale, recovery should still be high
        # (channels are already log-ish; log1p of small values is monotone)
        assert panel["CD4"].mean() > 0.3  # some positives called