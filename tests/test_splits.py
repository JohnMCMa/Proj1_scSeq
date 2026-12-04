"""Tests for leak-free donor/study splitting."""

from __future__ import annotations

import numpy as np
import pytest

from scseqfm.splits import donor_split, study_split, SplitAssignment


class TestDonorSplit:
    def test_no_donor_leakage(self, split_labels):
        """No donor may appear in both train and test."""
        donors = split_labels["donor"].to_numpy()
        split = donor_split(donors, test_fraction=0.25, seed=42)
        train_donors = set(donors[split.train])
        test_donors = set(donors[split.test])
        assert train_donors.isdisjoint(test_donors)

    def test_deterministic(self, split_labels):
        donors = split_labels["donor"].to_numpy()
        s1 = donor_split(donors, test_fraction=0.25, seed=42)
        s2 = donor_split(donors, test_fraction=0.25, seed=42)
        np.testing.assert_array_equal(s1.train, s2.train)
        np.testing.assert_array_equal(s1.test, s2.test)

    def test_different_seeds_differ(self, split_labels):
        donors = split_labels["donor"].to_numpy()
        s1 = donor_split(donors, test_fraction=0.25, seed=1)
        s2 = donor_split(donors, test_fraction=0.25, seed=999)
        # at least one mask should differ (with 6 donors, very likely)
        assert not np.array_equal(s1.train, s2.train)

    def test_masks_are_complementary(self, split_labels):
        donors = split_labels["donor"].to_numpy()
        split = donor_split(donors, test_fraction=0.3, seed=0)
        assert np.array_equal(split.train, ~split.test)
        assert split.n_train + split.n_test == len(donors)

    def test_too_few_donors_raises(self):
        with pytest.raises(ValueError, match="need >="):
            donor_split(["D1", "D1"], test_fraction=0.5, seed=0, min_donors_per_side=2)


class TestStudySplit:
    def test_leave_one_study_out(self, split_labels):
        studies = split_labels["study"].to_numpy()
        splits = list(study_split(studies, seed=0, holdout_studies=1))
        assert len(splits) == 1
        # the test side should be exactly one study
        test_studies = set(studies[splits[0].test])
        assert len(test_studies) == 1

    def test_all_studies_covered(self, split_labels):
        studies = split_labels["study"].to_numpy()
        splits = list(study_split(studies, seed=0, holdout_studies=2))
        assert len(splits) == 2
        covered = set()
        for s in splits:
            covered.update(studies[s.test].tolist())
        assert covered == set(studies)

    def test_no_study_leakage(self, split_labels):
        studies = split_labels["study"].to_numpy()
        for s in study_split(studies, seed=0, holdout_studies=1):
            train_studies = set(studies[s.train])
            test_studies = set(studies[s.test])
            assert train_studies.isdisjoint(test_studies)

    def test_deterministic(self, split_labels):
        studies = split_labels["study"].to_numpy()
        a = list(study_split(studies, seed=7, holdout_studies=2))
        b = list(study_split(studies, seed=7, holdout_studies=2))
        for x, y in zip(a, b):
            np.testing.assert_array_equal(x.train, y.train)
            np.testing.assert_array_equal(x.test, y.test)