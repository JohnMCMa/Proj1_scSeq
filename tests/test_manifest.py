"""Tests for the dataset manifest (reproducibility layer)."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from scseqfm.data import DatasetManifest, DatasetEntry, sha256_file


@pytest.fixture
def manifest_file(tmp_path: Path) -> Path:
    doc = {
        "datasets": {
            "demo": {
                "source": "test dataset",
                "accession": "ACC001",
                "url": "https://example.com/demo.h5ad",
                "sha256": "",
                "bytes": 0,
                "assembly": "GRCh38",
                "modality": ["rna"],
                "reference_labels": ["cell_type"],
            }
        }
    }
    path = tmp_path / "datasets.lock.yaml"
    with path.open("w") as fh:
        yaml.safe_dump(doc, fh)
    return path


class TestManifest:
    def test_load(self, manifest_file: Path):
        m = DatasetManifest.load(manifest_file)
        assert "demo" in m.names()
        e = m.get("demo")
        assert e.accession == "ACC001"
        assert e.assembly == "GRCh38"

    def test_get_unknown_raises(self, manifest_file: Path):
        m = DatasetManifest.load(manifest_file)
        with pytest.raises(KeyError):
            m.get("nope")

    def test_sha256_file(self, tmp_path: Path):
        f = tmp_path / "x.bin"
        f.write_bytes(b"hello")
        # known sha256 of b"hello"
        assert sha256_file(f) == (
            "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824"
        )

    def test_verify_missing_file(self, manifest_file: Path):
        m = DatasetManifest.load(manifest_file)
        # sha256 is empty -> not locked -> verify returns False
        assert m.verify("demo") is False

    def test_verify_matching_file(self, tmp_path: Path):
        # create a file, lock its sha, verify passes
        f = tmp_path / "data.bin"
        f.write_bytes(b"reproducible")
        digest = sha256_file(f)
        doc = {
            "datasets": {
                "d": {"accession": "X", "sha256": digest, "local_path": "data.bin"}
            }
        }
        lock = tmp_path / "lock.yaml"
        with lock.open("w") as fh:
            yaml.safe_dump(doc, fh)
        m = DatasetManifest.load(lock, root=tmp_path)
        assert m.verify("d") is True

    def test_verify_mismatch(self, tmp_path: Path):
        f = tmp_path / "data.bin"
        f.write_bytes(b"actual")
        doc = {
            "datasets": {
                "d": {"accession": "X", "sha256": "0" * 64, "local_path": "data.bin"}
            }
        }
        lock = tmp_path / "lock.yaml"
        with lock.open("w") as fh:
            yaml.safe_dump(doc, fh)
        m = DatasetManifest.load(lock, root=tmp_path)
        assert m.verify("d") is False