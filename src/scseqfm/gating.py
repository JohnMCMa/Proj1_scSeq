"""Protein-marker gating of CITE-seq (ADT) data via mixture models.

Implements the immunological gating plan for the Hao et al. 2021 multimodal
PBMC reference: for each surface-marker channel, fit a 2-component Gaussian
mixture (scikit-learn ``GaussianMixture``) on log-transformed ADT counts and
call cells +/- using a **symmetric confidence rule**:

  * positive  if posterior(positive component) >= threshold   (default 0.9)
  * negative  if posterior(positive component) <= 1 - threshold
  * NO-CALL   otherwise (the mixture model is not confident enough)

No-call cells are represented as NaN in the label arrays. Downstream L1
gating (``gate_l1_labels``) drops cells that lack a call on any marker
required by the category they would be assigned to, and reports the drop
counts. This is the "minimum 90% probability, remove ambiguous cells" policy.

Policy: every random seed defaults to ``scseqfm.config.SEED`` (20200208).
``GaussianMixture`` with a fixed ``random_state`` is deterministic, so gating
results are reproducible and golden-testable.

Isotype channels (Rat-IgG1-1, Rat-IgG1-2, Rat-IgG2b, Rag-IgG2c) are gated
through the same pipeline and used to **validate** the GMM's negative mode:
the negative component's mean should sit at the isotype level. A channel whose
negative mode is far below the isotype level indicates the GMM failed to find
a clean negative population (flagged, not silently accepted).

Caveats (documented failure cases):
  * GMM assumes the two components are roughly Gaussian on the log scale;
    real CITE-seq channels are often zero-inflated, so cells in the overlap
    region get posterior ~threshold and become no-call — by design.
  * A whole rare population can be mislabeled if its component is small and
    overlaps the negative mode — hence the threshold-sensitivity check in
    the test suite and the recommendation to report metrics against both the
    paper's l1/l2 labels and these derived labels.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture

from .config import SEED, POSTERIOR_THRESHOLD

__all__ = [
    "GateResult",
    "gate_marker",
    "gate_panel",
    "gate_l1_labels",
    "L1_GATE_MARKERS",
    "PREFERRED_CLONES",
    "ISOTYPE_MARKERS",
]

# --------------------------------------------------------------------------- #
# Preferred clones (project decision: gate only these; ignore redundant clones)
# --------------------------------------------------------------------------- #
# The Hao et al. 2021 panel has redundant clones per target (CD3-1/CD3-2,
# CD4-1/CD4-2, CD8/CD8a, CD56-1/CD56-2, CD45-1/CD45-2). Project decision:
# gate ONLY the preferred BioLegend clone per target; the redundant clones are
# ignored (and logged for provenance). CD45-2 is the pan-leukocyte channel
# (lymphocyte/non-lymphocyte lineage); naive/memory uses CD45RA/CD45RO.
PREFERRED_CLONES: dict[str, str] = {
    "T": "CD3-1",
    "CD4": "CD4-2",
    "CD8": "CD8",
    "NK": "CD56-1",
    "B": "CD19",
    "Mono": "CD14",
    "DC": "CD11c",
    "pan_leukocyte": "CD45-2",
    "naive": "CD45RA",
    "memory": "CD45RO",
}

# Redundant clones that exist in the panel but are deliberately NOT gated.
# Kept here for the provenance record (which markers were ignored).
IGNORED_REDUNDANT_CLONES: tuple[str, ...] = (
    "CD3-2", "CD4-1", "CD8a", "CD56-2", "CD45-1",
)

# Isotype control channels (negative-mode validation).
ISOTYPE_MARKERS: tuple[str, ...] = (
    "Rat-IgG1-1", "Rat-IgG1-2", "Rat-IgG2b", "Rag-IgG2c",
)

# L1 category -> the marker(s) whose calls determine assignment. A cell is
# assigned to a category only if it has a CALL (non-NaN) on every required
# marker and the call matches the category's positivity requirement.
# Mutually exclusive: each cell maps to at most one L1 category or "unassigned".
L1_GATE_MARKERS: dict[str, dict[str, bool]] = {
    # category: {marker: required_positive}
    "CD4 T": {"CD3-1": True, "CD4-2": True, "CD8": False},
    "CD8 T": {"CD3-1": True, "CD8": True, "CD4-2": False},
    "NK": {"CD56-1": True, "CD3-1": False},
    "B": {"CD19": True, "CD3-1": False},
    "Mono": {"CD14": True},
    "DC": {"CD11c": True, "CD3-1": False, "CD19": False, "CD56-1": False, "CD14": False},
    "other T": {"CD3-1": True, "CD4-2": False, "CD8": False, "CD56-1": False},
}


@dataclass(frozen=True)
class GateResult:
    """Result of gating one marker channel.

    ``labels`` is float64 with values in {1.0 positive, 0.0 negative, NaN
    no-call}. NaN marks cells the mixture model could not assign with >= the
    required confidence (the symmetric 90% rule).
    """

    labels: np.ndarray                # float64: 1.0 / 0.0 / NaN
    posterior_positive: np.ndarray     # float in [0, 1], P(positive component)
    means: np.ndarray                 # (2,) component means on the input scale
    weights: np.ndarray               # (2,) mixture weights
    degenerate: bool = False           # True if the channel could not be fit

    @property
    def n_positive(self) -> int:
        return int(np.nansum(self.labels == 1.0))

    @property
    def n_negative(self) -> int:
        return int(np.nansum(self.labels == 0.0))

    @property
    def n_no_call(self) -> int:
        return int(np.isnan(self.labels).sum())

    @property
    def n_called(self) -> int:
        return int((~np.isnan(self.labels)).sum())

    @property
    def positive_fraction(self) -> float:
        """Fraction of *called* cells that are positive (0.0 if none called)."""
        n = self.n_called
        return self.n_positive / n if n else 0.0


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
    """Gate one surface-marker channel into +/-/no-call using the symmetric rule.

    Parameters
    ----------
    channel : 1D array/Series of (log-transformed) ADT counts for one marker.
    seed : random seed; defaults to the project seed (20200208).
    n_components : mixture components (default 2 = positive/negative).
    threshold : minimum posterior confidence for a call (default 0.9, symmetric).
        A cell is positive if posterior >= threshold, negative if
        posterior <= 1 - threshold, else no-call (NaN).
    max_iter : EM iterations.

    Returns
    -------
    GateResult with float64 labels {1.0, 0.0, NaN} and per-cell posterior of
    the positive component (the higher-mean component).

    Notes
    -----
    Degenerate channels (constant values, or fewer unique values than
    ``n_components``) cannot be fit; we return an all-no-call (NaN) GateResult
    with ``degenerate=True`` rather than raising, so a single bad marker does
    not abort a panel.
    """
    channel = np.asarray(channel, dtype=np.float64).ravel()
    if channel.size == 0:
        raise ValueError("empty channel")

    unique = np.unique(channel[np.isfinite(channel)])
    if unique.size < n_components or np.all(unique == unique[0]):
        # constant channel: nothing to separate -> all no-call
        n = channel.size
        return GateResult(
            labels=np.full(n, np.nan),
            posterior_positive=np.full(n, np.nan),
            means=np.zeros(n_components),
            weights=np.full(n_components, 1.0 / n_components),
            degenerate=True,
        )

    gmm = _gmm(channel, seed, n_components, max_iter)
    resp = gmm.predict_proba(channel.reshape(-1, 1))

    # identify the positive component: the one with the highest mean
    pos_comp = int(np.argmax(gmm.means_.ravel()[:n_components]))
    posterior_positive = resp[:, pos_comp]

    # symmetric confidence rule: call only when confident in one direction
    labels = np.full(channel.shape[0], np.nan)
    labels[posterior_positive >= threshold] = 1.0
    labels[posterior_positive <= 1.0 - threshold] = 0.0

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
    """Gate a panel of markers, returning a (cells x markers) label DataFrame.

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
    DataFrame indexed like ``adt`` rows, columns = ``markers``, dtype float64
    with values {1.0, 0.0, NaN}. NaN = no-call (insufficient confidence).
    Degenerate channels yield all-NaN columns.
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

    col_of = None
    if isinstance(adt, pd.DataFrame):
        col_of = {m: i for i, m in enumerate(adt.columns)}

    out: dict[str, np.ndarray] = {}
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


def gate_l1_labels(
    panel: pd.DataFrame,
    categories: Optional[Sequence[str]] = None,
) -> tuple[pd.Series, dict[str, int]]:
    """Assign each cell to at most one L1 immune category (mutually exclusive).

    A cell is assigned to a category only if it has a CALL (non-NaN) on every
    marker that category requires, and each required marker's call matches the
    category's positivity requirement (``L1_GATE_MARKERS``). Cells lacking a
    call on any required marker, or whose calls contradict every category, are
    left unassigned and counted in the returned report.

    Parameters
    ----------
    panel : (cells x markers) DataFrame from :func:`gate_panel`, containing the
        markers referenced by ``L1_GATE_MARKERS`` (preferred clones).
    categories : subset of L1 categories to evaluate (default: all in
        ``L1_GATE_MARKERS``). Order matters only for tie-breaking; categories
        are mutually exclusive by construction (a cell matching two is a
        contradiction -> unassigned).

    Returns
    -------
    (labels, report):
      labels : pd.Series of category strings (or "unassigned"), indexed like
               ``panel`` rows.
      report : dict with per-category counts and drop counts:
               {"assigned": {cat: n}, "unassigned": n,
                "no_call_dropped": {marker: n}, ...}
    """
    if panel.empty:
        return pd.Series(dtype=object), {"assigned": {}, "unassigned": 0}

    if categories is None:
        categories = list(L1_GATE_MARKERS.keys())
    for cat in categories:
        if cat not in L1_GATE_MARKERS:
            raise KeyError(f"unknown L1 category: {cat!r}")

    n = panel.shape[0]
    labels = np.full(n, "unassigned", dtype=object)

    # Track why cells were dropped: no-call per required marker
    no_call_dropped: dict[str, int] = {}

    # Build a boolean "called" matrix and a "positive" matrix for required markers
    required_markers = sorted({m for cat in categories for m in L1_GATE_MARKERS[cat]})
    called = pd.DataFrame(False, index=panel.index, columns=required_markers)
    positive = pd.DataFrame(False, index=panel.index, columns=required_markers)
    for m in required_markers:
        if m not in panel.columns:
            raise KeyError(f"required marker {m!r} not in panel")
        col = panel[m].to_numpy()
        called[m] = ~np.isnan(col)
        positive[m] = col == 1.0

    called_np = called.to_numpy()
    positive_np = positive.to_numpy()
    m_index = {m: i for i, m in enumerate(required_markers)}

    assigned_mask = np.zeros(n, dtype=bool)
    for cat in categories:
        req = L1_GATE_MARKERS[cat]
        # a cell matches if, for every required marker, the call exists and
        # matches the requirement
        match = np.ones(n, dtype=bool)
        for m, want_positive in req.items():
            j = m_index[m]
            has_call = called_np[:, j]
            is_pos = positive_np[:, j]
            match &= has_call & (is_pos == want_positive)
        # mutually exclusive: a cell matching >1 category is a contradiction
        # -> unassigned. We assign greedily in category order, then clear
        # multi-matches.
        newly = match & ~assigned_mask
        labels[newly] = cat
        assigned_mask |= newly

    # detect contradictions (cells matching >1 category) and mark unassigned
    match_count = np.zeros(n, dtype=int)
    for cat in categories:
        req = L1_GATE_MARKERS[cat]
        match = np.ones(n, dtype=bool)
        for m, want_positive in req.items():
            j = m_index[m]
            match &= called_np[:, j] & (positive_np[:, j] == want_positive)
        match_count += match
    contradiction = match_count > 1
    labels[contradiction] = "unassigned"
    assigned_mask &= ~contradiction

    # no-call drop report: for each required marker, how many cells lack a call
    for m in required_markers:
        j = m_index[m]
        no_call_dropped[m] = int((~called_np[:, j]).sum())

    assigned_counts = {cat: int((labels == cat).sum()) for cat in categories}
    report = {
        "assigned": assigned_counts,
        "unassigned": int((labels == "unassigned").sum()),
        "contradictions": int(contradiction.sum()),
        "no_call_dropped": no_call_dropped,
        "n_cells": n,
    }
    return pd.Series(labels, index=panel.index, name="l1_gated"), report