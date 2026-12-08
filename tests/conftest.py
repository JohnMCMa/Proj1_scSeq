"""Shared pytest fixtures for the golden-data test suite."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

GOLDEN = ROOT / "tests" / "golden"


@pytest.fixture(scope="session")
def golden_dir() -> Path:
    return GOLDEN


@pytest.fixture(scope="session")
def input_counts() -> pd.DataFrame:
    return pd.read_csv(GOLDEN / "input_counts.csv", index_col=0)


@pytest.fixture(scope="session")
def gene_mapping():
    from scseqfm.harmonize import GeneMapping

    return GeneMapping.from_table(GOLDEN / "gene_mapping.tsv")


@pytest.fixture(scope="session")
def split_labels() -> pd.DataFrame:
    return pd.read_csv(GOLDEN / "split_labels.csv")


@pytest.fixture(scope="session")
def metrics_fixture():
    with np.load(GOLDEN / "metrics_fixture.npz") as d:
        return d["y_true"], d["y_prob"]


@pytest.fixture(scope="session")
def gating_fixture():
    with np.load(GOLDEN / "gating_fixture.npz") as d:
        return {k: d[k] for k in d.files}


@pytest.fixture(scope="session")
def l1_fixture():
    with np.load(GOLDEN / "l1_fixture.npz") as d:
        return {k: d[k] for k in d.files}


@pytest.fixture(scope="session")
def expected_summary() -> dict:
    import json

    with (GOLDEN / "expected" / "summary.json").open() as fh:
        return json.load(fh)