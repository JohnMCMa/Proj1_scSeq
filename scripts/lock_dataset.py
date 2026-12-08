#!/usr/bin/env python3
"""Lock a dataset's checksum into the manifest.

Works with ANY file format — the checksum is format-agnostic (SHA-256 of the
raw bytes). Use it for h5ad files, tarballs, mtx directories, CSVs, etc.

Usage:
    # h5ad file
    python scripts/lock_dataset.py --dataset hao2021_pbmc_multimodal --path data/raw/hao2021.h5ad

    # tarball (e.g. GSE151511_RAW.tar — a tar of per-patient tar.gz)
    python scripts/lock_dataset.py --dataset car_t_gse151511 --path data/raw/GSE151511_RAW.tar

    # a directory of mtx files (locks the directory's content hash)
    python scripts/lock_dataset.py --dataset some_mtx_dir --path data/raw/some_sample/

The checksum is computed over the raw file bytes (or, for a directory, over a
deterministic concatenation of its sorted member files). For tarballs, this
locks the ARCHIVE; the derived per-patient matrices are reproducible from it +
committed code, so no separate lock is needed (AGENTS.md policy 3).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from scseqfm.data import DatasetManifest, sha256_file  # noqa: E402


def _hash_path(path: Path) -> tuple[str, int]:
    """Return (sha256, bytes) for a file or directory.

    Files: SHA-256 of raw bytes. Directories: SHA-256 over a deterministic
    concatenation of sorted member file paths + contents (so the same directory
    content always yields the same hash, regardless of filesystem order).
    """
    if path.is_file():
        return sha256_file(path), path.stat().st_size
    if path.is_dir():
        import hashlib

        h = hashlib.sha256()
        total = 0
        for f in sorted(path.rglob("*")):
            if f.is_file():
                rel = f.relative_to(path).as_posix()
                h.update(rel.encode("utf-8"))
                h.update(b"\0")
                h.update(sha256_file(f).encode("ascii"))
                h.update(b"\0")
                total += f.stat().st_size
        return h.hexdigest(), total
    raise FileNotFoundError(path)


def main():
    parser = argparse.ArgumentParser(description="Lock a dataset checksum into the manifest")
    parser.add_argument("--dataset", required=True, help="dataset name (must exist in manifest)")
    parser.add_argument("--path", required=True, help="path to the downloaded file or directory")
    parser.add_argument("--bytes", type=int, default=0, help="override file size in bytes")
    parser.add_argument("--manifest", default=str(ROOT / "data/manifests/datasets.lock.yaml"))
    args = parser.parse_args()

    path = Path(args.path)
    if not path.exists():
        print(f"ERROR: {path} not found", file=sys.stderr)
        sys.exit(1)

    manifest = DatasetManifest.load(args.manifest, root=ROOT)
    if args.dataset not in manifest.entries:
        print(f"ERROR: dataset {args.dataset!r} not in manifest; known: {manifest.names()}", file=sys.stderr)
        sys.exit(1)

    entry = manifest.entries[args.dataset]
    digest, size = _hash_path(path)
    entry.sha256 = digest
    entry.bytes = args.bytes if args.bytes else size
    entry.local_filename = path.name if path.is_file() else ""

    manifest.save(args.manifest)
    kind = "directory" if path.is_dir() else "file"
    print(f"Locked {args.dataset} ({kind}): sha256={digest[:16]}... bytes={entry.bytes}")


if __name__ == "__main__":
    main()