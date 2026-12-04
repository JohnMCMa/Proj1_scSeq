"""Project-wide configuration constants.

SEED
    The single random seed for the entire project (project policy, set to
    20200208). Every function that accepts a seed defaults to this value:
    GMM gating, split generation, model initialisation, fixture generation.
    Tests that deliberately vary the seed to check seed-sensitivity are the
    only exception, and they pass the seed explicitly.
"""

SEED: int = 20200208

# Default decision rule for mixture-model gating: a cell is called positive
# when the posterior of the higher-mean component exceeds this threshold.
POSTERIOR_THRESHOLD: float = 0.5

__all__ = ["SEED", "POSTERIOR_THRESHOLD"]