"""Protein-marker gating of CITE-seq (ADT) data via mixture models.

Implements the immunological gating plan for the Hao et al. 2021 multimodal
PBMC reference: for each surface-marker channel, fit a 2-component Gaussian
mixture (scikit-learn ``GaussianMixture``) on log-transformed ADT counts and
call cells +/- by the posterior of the higher-mean component.

Policy: every random seed defaults to ``scseqfm.config.SEED`` (20200208).
``GaussianMixture`` with a fixed ``random_state`` is deterministic, so gating
results are reproducible and golden-testable.

Caveats (documented failure cases):
  * GMM assumes the two components are roughly Gaussian on the log scale;
    real CITE-seq channels are often zero-inflated, so cells in the overlap
    region get posterior ~0.5 and the gate is effectively a coin flip there.
  * A whole rare population can be mislabeled if its component is small and
    overlaps the negative mode — hence the threshold-sensitivity check in
    the test suite and the recommendation to report metrics against both the
    paper's l1/l2 labels and these derived labels.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture

from .config import SEED, POSTERIOR_THRESHOLD

__all__ = ["GateResult", "gate_marker", "gate_panel"]


@dataclass(frozen=True)
class GateResult:
    """Result of gating one marker channel."""

    labels: np.ndarray          # bool, True = positive
    posterior_positive: np.ndarray  # float in [0, 1], P(positive component)
    means: np.ndarray           # (2,) component means on the input scale
    weights: np.ndarray         # (2,) mixture weights
    degenerate: bool = False    # True if the channel could not be fit (constant)

    @property
    def n_positive(self) -> int:
        return int(self.labels.sum())

    @property
    def positive_fraction(self) -> float:
        return float(self.labels.mean()) if self.labels.size else 0.0


def _gmm(channel: np.ndarray, seed: int, n_components: int, max_iter: int) -> GaussianMixture:
    """Fit the mixture model. Single channel -> reshape to (n, 1)."""
    X = channel.reshape(-1, 1)
    gmm = GaussianMixture(
        n_components=n_components,
        random_state=seed,
        covariance_type="full",
        max_iter=max_iter,
        n_init=1,  # single init; deterministic given random_state
    )
    gmm.fit(X)
    return gmm


def gate_marker(
    channel: np.ndarray | pd.Series,
    seed: int = SEED,
    n_components: int = 2,
    threshold: float = POSTERIOR_THRESHOLD,
    max_iter: int = 100,
) -> GateResult:
    """Gate one surface-marker channel into +/- calls.

    Parameters
    ----------
    channel : 1D array/Series of (log-transformed) ADT counts for one marker.
    seed : random seed; defaults to the project seed (20200208).
    n_components : mixture components (default 2 = positive/negative).
    threshold : posterior cutoff for the positive component.
    max_iter : EM iterations.

    Returns
    -------
    GateResult with boolean labels and per-cell posterior of the positive
    component (the higher-mean component).

    Notes
    -----
    Degenerate channels (constant values, or fewer unique values than
    ``n_components``) cannot be fit; we return an all-negative GateResult
    with ``degenerate=True`` rather than raising, so a single bad marker does
    not abort a panel.
    """
    channel = np.asarray(channel, dtype=np.float64).ravel()
    if channel.size == 0:
        raise ValueError("empty channel")

    unique = np.unique(channel[np.isfinite(channel)])
    if unique.size < n_components or np.all(unique == unique[0]):
        # constant channel: nothing to separate
        n = channel.size
        return GateResult(
            labels=np.zeros(n, dtype=bool),
            posterior_positive=np.zeros(n),
            means=np.zeros(n_components),
            weights=np.full(n_components, 1.0 / n_components),
            degenerate=True,
        )

    gmm = _gmm(channel, seed, n_components, max_iter)
    resp = gmm.predict_proba(channel.reshape(-1, 1))

    # identify the positive component: the one with the highest mean
    pos_comp = int(np.argmax(gmm.means_.ravel()[:n_components]))
    posterior_positive = resp[:, pos_comp]
    labels = posterior_positive > threshold

    return GateResult(
        labels=labels,
        posterior_positive=posterior_positive,
        means=gmm.means_.ravel()[:n_components].copy(),
        weights=gmm.weights_[:n_components].copy(),
        degenerate=False,
    )


def gate_panel(
    adt: np.ndarray | pd.DataFrame,
    markers: Sequence[str],
    seed: int = SEED,
    threshold: float = POSTERIOR_THRESHOLD,
    log_transform: bool = True,
) -> pd.DataFrame:
    """Gate a panel of markers, returning a (cells x markers) bool DataFrame.

    Parameters
    ----------
    adt : (n_cells, n_markers) ADT matrix or DataFrame whose columns are
        marker names (proteins). Values may be raw counts; if ``log_transform``
        is True, log1p is applied before fitting (standard for ADT).
    markers : which marker columns to gate. Must exist as columns of ``adt``.
    seed, threshold : passed to :func:`gate_marker`.
    log_transform : apply log1p to raw ADT counts before GMM fitting.

    Returns
    -------
    DataFrame indexed like ``adt`` rows, columns = ``markers``, dtype bool.
    Degenerate channels yield all-False columns (see :class:`GateResult`).
    """
    if isinstance(adt, pd.DataFrame):
        missing = [m for m in markers if m not in adt.columns]
        if missing:
            raise KeyError(f"markers not found in adt columns: {missing}")
        X = adt.to_numpy(dtype=np.float64)
        idx = adt.index
    else:
        X = np.asarray(adt, dtype=np.float64)
        idx = pd.RangeIndex(X.shape[0])

    if X.ndim != 2:
        raise ValueError("adt must be 2D (cells x markers)")

    # map marker names -> column positions
    if isinstance(adt, pd.DataFrame):
        col_of = {m: i for i, m in enumerate(adt.columns)}
    else:
        col_of = None

    out = {}
    for m in markers:
        j = col_of[m] if col_of is not None else None
        channel = X[:, j] if j is not None else None
        if channel is None:
            raise KeyError(f"marker {m!r} not resolvable")
        if log_transform:
            channel = np.log1p(channel)
        res = gate_marker(channel, seed=seed, threshold=threshold)
        out[m] = res.labels

    return pd.DataFrame(out, index=idx)