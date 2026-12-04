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

__version__ = "0.1.0"

__all__ = [
    "load_counts",
    "log1p_normalize",
    "deterministic_embed",
    "run_pipeline",
    "__version__",
]