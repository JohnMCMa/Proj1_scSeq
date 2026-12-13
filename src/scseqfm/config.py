"""Project-wide configuration constants.

SEED
    The single random seed for the entire project (project policy, set to
    20200208). Every function that accepts a seed defaults to this value:
    GMM gating, split generation, model initialisation, fixture generation.
    Tests that deliberately vary the seed to check seed-sensitivity are the
    only exception, and they pass the seed explicitly.
"""

SEED: int = 20200208

# Geneformer V2-104M special-token names (tokenizer.py CLS_TOKEN/EOS_TOKEN).
# The integer IDs live in the token dictionary (0 and 1 by construction).
CLS_TOKEN = "<cls>"
EOS_TOKEN = "<eos>"

# Default decision rule for mixture-model gating (SYMMETRIC confidence rule):
# a cell receives a call only when the posterior of the higher-mean component
# is >= this value (positive) or <= 1 - this value (negative). Cells with a
# posterior in the open interval (1 - threshold, threshold) are NO-CALL (NaN):
# the mixture model is not confident enough to assign them. This is the
# "minimum 90% probability" policy — at threshold=0.9 a cell needs >=90%
# confidence in one direction to be called, else it is dropped from gating.
POSTERIOR_THRESHOLD: float = 0.9

__all__ = ["SEED", "POSTERIOR_THRESHOLD", "CLS_TOKEN", "EOS_TOKEN"]