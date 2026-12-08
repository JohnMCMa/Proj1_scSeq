"""scseqfm — single-cell sequencing foundation-model toolkit.

The public, spec-independent surface of the project lives here. Heavy /
scientific dependencies are imported lazily so that the golden-data test
harness (and CI) only needs NumPy to run.
"""

from .core import (
    load_counts,
    log1p_normalize,
    deterministic_embed,
    run_pipeline,
)
from .config import SEED, POSTERIOR_THRESHOLD
from .gating import (
    GateResult,
    gate_marker,
    gate_panel,
    gate_l1_labels,
    L1_GATE_MARKERS,
    PREFERRED_CLONES,
    ISOTYPE_MARKERS,
)

__version__ = "0.1.0"

__all__ = [
    "load_counts",
    "log1p_normalize",
    "deterministic_embed",
    "run_pipeline",
    "SEED",
    "POSTERIOR_THRESHOLD",
    "GateResult",
    "gate_marker",
    "gate_panel",
    "gate_l1_labels",
    "L1_GATE_MARKERS",
    "PREFERRED_CLONES",
    "ISOTYPE_MARKERS",
    "__version__",
]