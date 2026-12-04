"""Leak-free train/test splitting by donor and by study.

The spec requires: "splits by donor and by study so nothing leaks." Two
orthogonal split schemes are provided:

  * :func:`donor_split` — grouped K-fold / train-test where every cell from a
    given donor lands in exactly one side. Prevents donor-level leakage (the
    same individual's cells appearing in both train and test).
  * :func:`study_split` — leave-one-study-out: train on a subset of studies,
    test on the held-out study. Prevents batch/study leakage and powers the
    cross-study transfer experiment.

Both are deterministic given a seed and operate on plain label arrays /
DataFrames so they are trivially testable against golden expectations.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Sequence

import numpy as np
import pandas as pd

from .config import SEED

__all__ = ["donor_split", "study_split", "SplitAssignment"]


@dataclass(frozen=True)
class SplitAssignment:
    """Result of a split: boolean masks aligned to the input order."""

    train: np.ndarray
    test: np.ndarray

    def __post_init__(self) -> None:
        if self.train.shape != self.test.shape:
            raise ValueError("train/test masks must have the same shape")
        if self.train.dtype != bool or self.test.dtype != bool:
            raise ValueError("masks must be boolean")

    @property
    def n_train(self) -> int:
        return int(self.train.sum())

    @property
    def n_test(self) -> int:
        return int(self.test.sum())

    def to_frame(self, index: pd.Index | None = None) -> pd.DataFrame:
        idx = index if index is not None else pd.RangeIndex(len(self.train))
        return pd.DataFrame({"train": self.train, "test": self.test}, index=idx)


def _as_array(x: Sequence | np.ndarray | pd.Series) -> np.ndarray:
    if isinstance(x, pd.Series):
        return x.to_numpy()
    return np.asarray(x)


def donor_split(
    donor_ids: Sequence[str] | np.ndarray,
    test_fraction: float = 0.2,
    seed: int = SEED,
    min_donors_per_side: int = 1,
) -> SplitAssignment:
    """Split cells into train/test such that no donor appears on both sides.

    Donors are shuffled with a fixed seed and assigned greedily to the smaller
    side until the target test fraction is met. Deterministic given ``seed``.

    Raises ``ValueError`` if there are too few donors to satisfy
    ``min_donors_per_side`` on both sides.
    """
    donors = _as_array(donor_ids)
    if donors.ndim != 1:
        raise ValueError("donor_ids must be 1D")
    if not 0.0 < test_fraction < 1.0:
        raise ValueError("test_fraction must be in (0, 1)")

    unique_donors = np.array(sorted(set(donors.tolist())), dtype=object)
    if len(unique_donors) < 2 * min_donors_per_side:
        raise ValueError(
            f"need >= {2 * min_donors_per_side} donors to split; got {len(unique_donors)}"
        )

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(unique_donors))
    shuffled = unique_donors[order]

    # greedily fill the test side until we reach the target count
    n = len(donors)
    target_test = int(round(n * test_fraction))
    test_donor_set: list = []
    filled = 0
    for d in shuffled:
        if filled >= target_test:
            break
        test_donor_set.append(d)
        filled += int((donors == d).sum())

    test_mask = np.isin(donors, np.array(test_donor_set, dtype=object))
    train_mask = ~test_mask
    return SplitAssignment(train=train_mask, test=test_mask)


def study_split(
    study_ids: Sequence[str] | np.ndarray,
    seed: int = SEED,
    holdout_studies: int = 1,
) -> Iterator[SplitAssignment]:
    """Leave-one-(or-more)-study-out splitter.

    Yields one :class:`SplitAssignment` per held-out study: train = all cells
    from the other studies, test = cells from the held-out study. Deterministic
    given ``seed`` (study ordering is shuffled first).

    Use this for the cross-study transfer experiment: train on study A, test on
    study B, and vice versa.
    """
    studies = _as_array(study_ids)
    if studies.ndim != 1:
        raise ValueError("study_ids must be 1D")
    unique = np.array(sorted(set(studies.tolist())), dtype=object)
    if len(unique) < holdout_studies:
        raise ValueError(
            f"need >= {holdout_studies} studies; got {len(unique)}"
        )

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(unique))
    shuffled = unique[order]

    for held in shuffled[:holdout_studies]:
        test_mask = studies == held
        train_mask = ~test_mask
        yield SplitAssignment(train=train_mask, test=test_mask)