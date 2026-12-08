"""Dataset manifest: the reproducibility source of truth.

Large raw files are NOT committed to Git. Instead, ``data/manifests/
datasets.lock.yaml`` records, for each dataset, its source/accession, URL,
SHA-256 checksum, size, assembly, modality, and labels. The pipeline and CI
verify downloaded files against this lock so that "the same inputs" is a
checkable, auditable claim rather than a hope.

This module loads and validates that manifest. It is dependency-light (PyYAML +
stdlib) so it can run in CI without the heavy stack.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml

__all__ = ["DatasetEntry", "DatasetManifest", "sha256_file"]


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    """Stream a file and return its hex SHA-256 (memory-safe for large files)."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            buf = fh.read(chunk)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


@dataclass
class DatasetEntry:
    """One dataset's reproducibility record."""

    name: str
    source: str = ""
    accession: str = ""
    url: str = ""
    sha256: str = ""
    bytes: int = 0
    assembly: str = ""          # "GRCh38" | "hg19" | ""
    modality: list[str] = field(default_factory=list)
    reference_labels: list[str] = field(default_factory=list)
    license: str = ""
    citation: str = ""
    retrieved: str = ""
    local_path: str = ""        # runtime-only: path relative to repo root
    local_filename: str = ""    # persisted: on-disk filename within data/raw/
    ingest_format: str = ""     # "10x_mtx_tar" | "h5ad" | "" — dispatch key for the ingest stage
    notes: str = ""             # free-form provenance notes (structure, quirks)

    def is_locked(self) -> bool:
        return bool(self.sha256) and bool(self.accession or self.url)


@dataclass
class MergeSpec:
    """How to combine component datasets into one logical dataset."""

    name: str
    components: list[str] = field(default_factory=list)
    join: str = ""            # join key (e.g. "barcode")
    primary_rna: str = ""     # which component is the RNA primary
    notes: str = ""


@dataclass
class DatasetManifest:
    """A collection of :class:`DatasetEntry` keyed by name."""

    entries: dict[str, DatasetEntry] = field(default_factory=dict)
    merges: dict[str, MergeSpec] = field(default_factory=dict)
    root: Path = field(default_factory=lambda: Path("."))

    # -- load / save ----------------------------------------------------- #
    @classmethod
    def load(cls, path: str | Path, root: str | Path | None = None) -> "DatasetManifest":
        path = Path(path)
        root = Path(root) if root is not None else path.parent.parent.parent
        with path.open("r", encoding="utf-8") as fh:
            doc = yaml.safe_load(fh) or {}
        manifest = cls(root=root)
        for name, rec in (doc.get("datasets") or {}).items():
            manifest.entries[name] = DatasetEntry(name=name, **(rec or {}))
        for name, rec in (doc.get("merges") or {}).items():
            manifest.merges[name] = MergeSpec(name=name, **(rec or {}))
        return manifest

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        doc = {"datasets": {}}
        for name, e in sorted(self.entries.items()):
            doc["datasets"][name] = {
                k: v
                for k, v in e.__dict__.items()
                if k not in ("name", "local_path") and v not in ("", [], 0, None)
            }
            # local_filename is persisted (so verify() can find URL-named files)
            if e.local_filename:
                doc["datasets"][name]["local_filename"] = e.local_filename
        with path.open("w", encoding="utf-8") as fh:
            yaml.safe_dump(doc, fh, sort_keys=True, default_flow_style=False)

    # -- ingest format dispatch ------------------------------------------- #
    def ingest_format(self, name: str) -> str:
        """Return the ingest format for a dataset ("10x_mtx_tar", "h5ad", ...)."""
        return self.get(name).ingest_format or "h5ad"

    # -- merges ---------------------------------------------------------- #
    def merge_components(self, merge_name: str) -> list[DatasetEntry]:
        """Return the component entries for a logical merge, in order."""
        spec = self.merges.get(merge_name)
        if spec is None:
            raise KeyError(f"unknown merge: {merge_name!r}; known: {sorted(self.merges)}")
        return [self.get(c) for c in spec.components]

    def merge_spec(self, merge_name: str) -> MergeSpec:
        if merge_name not in self.merges:
            raise KeyError(f"unknown merge: {merge_name!r}; known: {sorted(self.merges)}")
        return self.merges[merge_name]

    # -- access ---------------------------------------------------------- #
    def get(self, name: str) -> DatasetEntry:
        if name not in self.entries:
            raise KeyError(f"unknown dataset: {name!r}; known: {sorted(self.entries)}")
        return self.entries[name]

    def names(self) -> list[str]:
        return sorted(self.entries)

    def resolve_local(self, name: str) -> Path:
        """Return the on-disk path for a dataset, relative to the repo root.

        Resolution order: explicit ``local_path`` (runtime), then the persisted
        ``local_filename`` within ``data/raw/``, then ``data/raw/{name}``.
        """
        e = self.get(name)
        if e.local_path:
            return self.root / e.local_path
        if e.local_filename:
            return self.root / "data/raw" / e.local_filename
        return self.root / "data/raw" / name

    # -- verification ---------------------------------------------------- #
    def verify(self, name: str) -> bool:
        """Check a downloaded file against its locked SHA-256. Returns True if
        the file is present and matches; False otherwise (missing or mismatch)."""
        e = self.get(name)
        path = self.resolve_local(name)
        if not path.exists():
            return False
        if not e.sha256:
            return False  # not locked -> cannot verify
        return sha256_file(path) == e.sha256

    def verify_all(self) -> dict[str, bool]:
        return {name: self.verify(name) for name in self.names()}